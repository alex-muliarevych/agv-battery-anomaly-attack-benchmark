"""Phase 3 arm dispatch: Phase 2 arms unchanged + VG threshold siblings (VG98 / VG995 / VG999)."""
from . import joint as J
from . import protocol3 as P3


def thr_of(jf, q: str) -> float:
    return {"q98": jf.thr_alt["G98"], "q99": jf.thr_g, "q995": jf.thr_alt["G995"], "q999": jf.f23.base.cs_thr}[q]


def predict3(arm, jf, v, i, spd, gate=None, s_clean=None):
    if arm in P3.VG_Q:
        return J.route(jf, v, i, spd, thr=thr_of(jf, P3.VG_Q[arm]), always_vfree=True, gate=gate)
    return J.predict(arm, jf, v, i, spd, gate=gate, s_clean=s_clean)
