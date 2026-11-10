"""Path tracer 'path_curves' = Mitsuba's 'path' (same MIS, same emitter / BSDF sampling) that ignores hits on the inside
of curves, so that cuda (OptiX) renders behave like llvm (Embree).

Why: a ray that continues INTO a curve (transmission, e.g. the delta T of the yarn model or the TT lobe of a fiber)
starts inside the tube.  Embree treats a polyline as one connected tube, so on llvm the ray passes through, as the
far-field fiber / yarn models assume.  OptiX intersects each segment as its own tube: near a joint, a ray inside
segment k is outside segment k +- 1 and hits its OUTER wall at once (about 90% of inward rays on helical fibers, at
about 0.1 radius; never the same segment, never a back face).  So on cuda every transmitted path gets a spurious extra
interaction and the image is about 6% darker (fleece fibers: GPU 0.937 vs CPU 0.999 of the reference, 2026-10-30).

Rule: a ray that leaves a curve surface inwards (dot(d, n_origin) < 0) ignores hits on the same shape whose primitive
(segment) index is within `neighbours` (2) of the origin's or of the last skipped one (so a ray running along the tube
skips the chain of neighbours), and is continued from there; also any hit seen from inside a curve (dot(n, d) > 0) is
ignored.  Applied to path rays and to shadow rays.  On llvm none of these hits occurs, so this integrator gives the same
estimator as 'path' there.

The loop is a plain Python loop (wavefront): render with the megakernel disabled (dr.JitFlag.LoopRecord / VCallRecord
off), as needed anyway for BSDFs that call PyTorch.  Props: max_depth (-1 = unbounded), rr_depth (5), hide_emitters
(False), max_skips (8 skipped hits per ray at most), neighbours (2), stats (False: count the skipped hits by kind,
costs time), compact (0.5: gather the live paths into shorter
arrays once fewer than this fraction of the lanes is alive; the sampler is then re-seeded, so the random numbers differ
from 'path' but the estimator is the same).

Usage:  import path_curves; path_curves.register()   (after mi.set_variant), then {'type': 'path_curves', ...}
"""
import mitsuba as mi
import drjit as dr

CURVES = (1, 4)                     # mi.ShapeType.BSplineCurve, mi.ShapeType.LinearCurve


def _is_curve(si):
    st = si.shape.shape_type()
    out = dr.eq(st, CURVES[0])
    for c in CURVES[1:]:
        out |= dr.eq(st, c)
    return out


def mis_weight(a, b):
    a2 = dr.sqr(a)
    w = dr.select(a > 0, a2 / (a2 + dr.sqr(b)), 0)
    # as Mitsuba's path.cpp: a tiny pdf (a^2 flushed to 0) with b == 0 gives 0/0
    return dr.select(dr.isfinite(w), w, 0)


class PathCurves(mi.SamplingIntegrator):
    def __init__(self, props):
        mi.SamplingIntegrator.__init__(self, props)
        md = props.get('max_depth', -1)
        self.max_depth = 0xffffffff if md < 0 else md
        rr = props.get('rr_depth', 5)
        self.rr_depth = 0xffffffff if rr < 0 else rr
        self.hide_emitters = props.get('hide_emitters', False)
        self.max_skips = props.get('max_skips', 8)
        self.nb = props.get('neighbours', 2)
        self.compact = props.get('compact', 0.5)
        self.with_stats = props.get('stats', False)
        self.skipped = 0                                     # statistics: skipped hits (path + shadow rays)
        self.stats = {'skip_inside': 0, 'skip_neighbour': 0, 'bounce_iterations': 0}

    @staticmethod
    def _origin(si, d):
        """(shape, segment index, inward) of a ray leaving the interaction si in world direction d"""
        return si.shape, si.prim_index, si.is_valid() & _is_curve(si) & (dr.dot(d, si.n) < 0)

    def _skip(self, hit, d, origin, last, active):
        """hit to ignore: seen from inside, or (inward ray) a segment within self.nb of the origin or of the last skip"""
        shape, prim, inward = origin
        valid = active & hit.is_valid() & _is_curve(hit)
        p, k = hit.prim_index, self.nb
        near = ((p + k >= prim) & (prim + k >= p)) | ((p + k >= last) & (last + k >= p))
        inside = valid & (dr.dot(hit.n, d) > 0)
        neighbour = valid & ~inside & inward & dr.eq(hit.shape, shape) & near
        self._last_split = (inside, neighbour)
        return inside | neighbour

    def _count(self, m):
        """any hit to skip?  (with props 'stats': also count them; dr.count costs about 1 ms per call)"""
        if not self.with_stats:
            return dr.any(m)
        c = dr.count(m)
        c = c if isinstance(c, int) else int(c[0])
        if c:
            for key, x in zip(('skip_inside', 'skip_neighbour'), self._last_split):
                n = dr.count(x)
                self.stats[key] += n if isinstance(n, int) else int(n[0])
        self.skipped += c
        return c

    def _intersect(self, scene, ray, active, origin):
        si = scene.ray_intersect(ray, active)
        last = origin[1]
        for _ in range(self.max_skips):
            skip = self._skip(si, ray.d, origin, last, active)
            if not self._count(skip):
                break
            last = dr.select(skip, si.prim_index, last)
            si = dr.select(skip, scene.ray_intersect(si.spawn_ray(ray.d), skip), si)
        return si

    def _visible(self, scene, si, ds, active):
        ray = si.spawn_ray_to(ds.p)
        origin = self._origin(si, ray.d)
        last = origin[1]
        occluded = mi.Bool(False)
        todo = mi.Bool(active)
        for _ in range(self.max_skips + 1):
            hit = scene.ray_intersect(ray, todo)
            skip = self._skip(hit, ray.d, origin, last, todo)
            occluded |= todo & hit.is_valid() & ~skip
            todo = skip
            if not self._count(skip):
                break
            last = dr.select(skip, hit.prim_index, last)
            ray = dr.select(skip, hit.spawn_ray_to(ds.p), ray)
        return active & ~occluded

    def sample(self, scene, sampler, ray_, medium=None, active=True):
        ray = mi.Ray3f(ray_)
        n_full = dr.width(ray)
        active = dr.full(mi.Bool, True, n_full) & active
        throughput = dr.full(mi.Spectrum, 1.0, n_full)
        result = dr.zeros(mi.Spectrum, n_full)
        eta = dr.full(mi.Float, 1.0, n_full)
        depth = dr.zeros(mi.UInt32, n_full)
        valid_ray = dr.full(mi.Bool, (not self.hide_emitters) and scene.environment() is not None, n_full)
        prev_si = dr.zeros(mi.SurfaceInteraction3f, n_full)
        prev_bsdf_pdf = dr.full(mi.Float, 1.0, n_full)
        prev_bsdf_delta = dr.full(mi.Bool, True, n_full)
        ctx = mi.BSDFContext()
        origin = self._origin(prev_si, ray.d)                # camera rays: no origin (inward = False)
        # Compaction: once fewer than self.compact of the lanes are alive, the live paths are gathered into shorter
        # arrays (idx = their pixel sample), their partial results are flushed into the full-size buffers, and the
        # sampler is re-seeded for the new width (independent sampler: a fresh stream, seeded from the old one).
        idx = dr.arange(mi.UInt32, n_full)
        L_full = dr.zeros(mi.Spectrum, n_full)
        V_full = dr.zeros(mi.Bool, n_full)

        def flush():
            dr.scatter_reduce(dr.ReduceOp.Add, L_full, result, idx)
            dr.scatter(V_full, True, idx, valid_ray)

        while True:
            sel = dr.compress(active)
            n_act = dr.width(sel)
            if n_act == 0:
                break
            if n_act < self.compact * dr.width(active):
                seed = int(dr.max(sampler.next_1d(active))[0] * 2 ** 31) + self.stats['bounce_iterations']
                flush()
                g = lambda x: dr.gather(type(x), x, sel)          # noqa: E731
                ray, throughput, eta, depth, valid_ray = g(ray), g(throughput), g(eta), g(depth), g(valid_ray)
                prev_si, prev_bsdf_pdf, prev_bsdf_delta, idx = g(prev_si), g(prev_bsdf_pdf), g(prev_bsdf_delta), g(idx)
                origin = tuple(g(x) for x in origin)
                result = dr.zeros(mi.Spectrum, n_act)
                active = dr.full(mi.Bool, True, n_act)
                sampler.seed(seed, n_act)
                dr.eval(ray, throughput, eta, depth, valid_ray, prev_si, prev_bsdf_pdf, prev_bsdf_delta, idx, *origin)
            self.stats['bounce_iterations'] += 1
            si = self._intersect(scene, ray, active, origin)

            # direct emission (MIS with the previous BSDF sample)
            ds = mi.DirectionSample3f(scene, si, prev_si)
            em_pdf = dr.select(active & ~prev_bsdf_delta,
                               scene.pdf_emitter_direction(prev_si, ds, active & ~prev_bsdf_delta), 0.0)
            mis_bsdf = mis_weight(prev_bsdf_pdf, em_pdf)
            em_val = ds.emitter.eval(si, active & (prev_bsdf_pdf > 0))
            result = dr.select(active, result + throughput * em_val * mis_bsdf, result)

            active_next = active & (depth + 1 < self.max_depth) & si.is_valid()
            if not dr.any(active_next):
                break
            bsdf = si.bsdf(ray)

            # emitter sampling
            active_em = active_next & mi.has_flag(bsdf.flags(), mi.BSDFFlags.Smooth)
            ds, em_weight = scene.sample_emitter_direction(si, sampler.next_2d(active_em), False, active_em)
            active_em &= dr.neq(ds.pdf, 0.0)
            active_em = self._visible(scene, si, ds, active_em)
            wo = si.to_local(ds.d)

            # BSDF evaluation and sampling
            s1, s2 = sampler.next_1d(active_next), sampler.next_2d(active_next)
            bsdf_val, bsdf_pdf = bsdf.eval_pdf(ctx, si, wo, active_em)
            bs, bsdf_weight = bsdf.sample(ctx, si, s1, s2, active_next)

            mis_em = dr.select(ds.delta, 1.0, mis_weight(ds.pdf, bsdf_pdf))
            result = dr.select(active_em, result + throughput * bsdf_val * em_weight * mis_em, result)

            # continue the path
            d_next = si.to_world(bs.wo)
            ray = dr.select(active_next, si.spawn_ray(d_next), ray)
            origin = tuple(dr.select(active_next, a, b) for a, b in zip(self._origin(si, d_next), origin))
            throughput = dr.select(active_next, throughput * bsdf_weight, throughput)
            eta = dr.select(active_next, eta * bs.eta, eta)
            valid_ray |= active & si.is_valid() & ~mi.has_flag(bs.sampled_type, mi.BSDFFlags.Null)
            prev_si = dr.select(active_next, si, prev_si)
            prev_bsdf_pdf = dr.select(active_next, bs.pdf, prev_bsdf_pdf)
            prev_bsdf_delta = dr.select(active_next, mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta), prev_bsdf_delta)
            depth = dr.select(active & si.is_valid(), depth + 1, depth)

            tmax = dr.max(throughput)
            rr_prob = dr.minimum(tmax * dr.sqr(eta), 0.95)
            rr_active = depth >= self.rr_depth
            rr_continue = sampler.next_1d(active_next) < rr_prob
            throughput = dr.select(active_next & rr_active, throughput / rr_prob, throughput)
            active = active_next & (~rr_active | rr_continue) & dr.neq(tmax, 0.0)
            dr.eval(ray, throughput, result, eta, depth, valid_ray, prev_si, prev_bsdf_pdf, prev_bsdf_delta, active,
                    origin[1], origin[2])

        flush()
        return dr.select(V_full, L_full, 0.0), V_full, []

    def aov_names(self):
        return []

    def to_string(self):
        return f'PathCurves[max_depth={self.max_depth}, rr_depth={self.rr_depth}, max_skips={self.max_skips}]'


def register():
    mi.register_integrator('path_curves', lambda props: PathCurves(props))
