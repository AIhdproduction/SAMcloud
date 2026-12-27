# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Checkpoints of existing projects were pickled before the scene model got its newest fields; every reader must take them."""

from __future__ import annotations

import base64
import pickle
import zlib

import pytest

from samcloud.bim.core.geometry import scene_geometry
from samcloud.bim.core.model import Scene

# zlib + base85 of pickle.dumps(Scene) made with the code of commit 2f84353: a wall, a ceiling, a stair and a tree, from
# before follows_ceiling, stairs_over, cut_out, rises_to, upstands and treads existed.
OLD_SCENE = (
    'c-p;I&2Jnv6i;dPBfFaofufcJsK+8zxgaDegp#VEQ7IWhw^jKz&Wv~M-'
    '5Jlw_9WR#mCB(&gi#S05cI%T#RY^=Z{>!B1mXrK`Y%9>#DPD6XM1L6^Ck7vk!II^_Vau1_kQnru1tPBF+E`){g}j&AI51gx5}b9KNe&ziUShPNuO|%=}O1`Z'
    ')H!son6k3={iCI^A$pN)|Ngc5k_l7NEY+#>;YYuL@CC5GNTiEW<|t(;;T*}E6$-'
    '6quva#!brxc@WIr+t`MF^GSiJk*xhlPw=z8`LmXvSvvZlAS!0r|vXH4EGAdv}SEL^&B%?DX1TzAaCgVXI3l#Hk=rpHuNk9~4q1oL!V<n4D07`ACMCz+lkTJa'
    'mi*S!PW1uv3#!Q#Z%$QkciXyv1y6v+n4vE0rCnyndmxU1SK@~z!Z9l|Pq6jA_!HQ;j0-TBk>oJbvZWqAJmL~FN_uySP#uqa4^sG-He%?c@>mz%n@oVOklb-'
    '4Nr>rc;ZPmGT1g9!SVeAheH1L6^I7B31D%;d;vY`ZqOiKU)OuU!shY(7J0p^PN$gTnlJbidf+GQjRBm%Et=~|`_jjbhutzkusPPz)|VG7WJL`|)xEDS6=U{;'
    'd~5<j%#iW(+vPo0D$B3wz!y2*7MhM7LPFJFqyx_J?HKIf)8xc2}HGJ0B14uAm$s%F0JteJ1Yl0|5$gj3f5#f#SROd?1?x{Q+m86UyH&iRwx;>mN1fG@`pkm5'
    'M7n@C@<M48Hf`9Xzy=D%iC5SaJ$l#8~QB-l3#GJ6ADFJN(tHG`KMRue2R6a-z;4dc&>n{E%U0%;R_apxVN41o}r79QNaGNmZ<2b@5-'
    'OY^^dW}fT1N(t*xIBQ`tZyL>2EXgi<>gj$e73(q|yO3w}tnu&pZBk%h6<UfS!f~(~;vsYo2pQs;UIvB;hQk+(a7Re>C|?9{E^wI;A5JBZy#C17ls@gz6W2ha'
    'PcMB)p8=*}UGJvcFFa})k4_f?aHf{>0gu<Y^QINXI6$ie3qaoNub&qTpj4)?=@qkQ+y<osDrwhQ(k+`9<f_-uwgJVS5TTf3v6-$BZrXr3y0KDD4JwW-'
    '1u9UK5Zk7H*tJK*IJm(}e$>et3y9G*RTB{<m~S~zTh7PZ(VGrH!KMI-'
    '$aIV`L2}}$?ScqzfS~S!e*(G~jGIZ!xI%uMLM3^+;m5q2+xH4Y912wfS8Cf&wc~~+x|B<3p)R@#k4^C#mSYBIMy_08-'
    'sZ*~1EUQh+bq#urXBhgy^v#F%ln;)xSe;oJqsQ5Zc>k~(3{3I?btHzm=;Jcc=RGYPG5%i6?k9u=xZK*9f<g*N0A4{fROpod)8PjP8BQ?aQxU_g|=6Tm9mBUN'
    'H)?fWkgRw8(VWVQ&wIp2{9*#$0C9{@QQg}ik?0wp~sBQGnMgUUd7XZXM~{Lo8}4aTsH;jnOsW(Jo8GNf1<xQjOpg(jJ^-'
    '=2lOMlwMk8hege}^>Gg4ZKlkVt9{tjzUwQOvkKWi$2l@^DmVO7C-'
    '^2UEzUi#kTgD`_)iI;}QhD2^@^+rex=E!|yoX#i?bf|ANxMt)|K=$u2BsSZOc2*7N=U=9-&NLG09W=%MK`1(NnRsoE4l@(g9uc#&-'
    'q^)&n7qiZ0ME}1iDN}c+aZ;ap&sew_dudYu(W7%zL48_p}x5{BCjwj|{be1oo;ZjvTo-Q>+wJ9ZU3oMT4yJSejBQ)n*H|@%!NCC+$-n@E5&9|Dkv3-'
    '$e(!pNyFV5Q)X<JPh{XOTT&mQU;W<gPb*ofHg}b?g^YgbcN=<FsNZn?b!<I@Qug^Xk!SqdUQ9Fs`kRXG)AMr(!!A(?6xo9{(;YG)AZoh8+8HQcBhsr^S>82u'
    '+xzgC#E~M+%&f`nvdE-eo#cPX~O0sV%qJn3`QF}1;bKMe6N<o=^r+r4*HM6U;h#Fa|C`$2G|AjMP-qC(cOmTriHJlGy>};5Ar_oB-'
    'OP5J{s1*?B%hmd(o}V{SP!_=ez'
)


def _bytes() -> bytes:
    return zlib.decompress(base64.b85decode(OLD_SCENE))


def test_the_stored_scene_is_really_from_before_the_fields():
    assert b"thickness" in _bytes()
    for name in (b"follows_ceiling", b"stairs_over", b"cut_out", b"rises_to", b"upstands", b"treads"):
        assert name not in _bytes()


def _check(scene: Scene) -> None:
    for element in scene.elements.values():
        missing = set(type(element.params).model_fields) - set(element.params.__dict__)
        assert not missing, (element.id, missing)
    wall, ceiling, stair = (scene.elements[name].params for name in ("wall", "ceiling", "stair"))
    assert (wall.follows_ceiling, wall.stairs_over, wall.cut_out) == (False, [], [])
    assert (ceiling.rises_to, ceiling.upstands, stair.treads) == (None, [], [])
    assert (wall.thickness, stair.step_count) == (0.2, 5)
    # the same scene as the JSON way, which validates, gives
    assert Scene.model_validate_json(scene.model_dump_json()) == scene


def test_chain_checkpoint(tmp_path):
    from samcloud.drone.run_environment import _load

    (tmp_path / "scene.pkl").write_bytes(_bytes())
    _check(_load(tmp_path / "scene.pkl"))


def test_assistant_checkpoint(tmp_path):
    from samcloud.assistant.domains.outdoor_scene import load_pickle_cached

    (tmp_path / "scene.pkl").write_bytes(_bytes())
    _check(load_pickle_cached(tmp_path / "scene.pkl"))


def test_stored_edits_of_a_drone_project_are_measured_against_its_cloud(tmp_path):
    """Without the cloud every removal the assistant made earlier is refused, and the element is back in the next export."""
    import numpy as np

    from samcloud.assistant.domains.outdoor import OutdoorDomain
    from samcloud.assistant.history import History
    from samcloud.drone.contracts import PointSet

    cache = tmp_path / "products" / "environment" / "cache"
    cache.mkdir(parents=True)
    points = PointSet(xyz=np.zeros((4, 3)), classes=np.zeros(4, dtype=np.uint8))
    (cache / "load.pkl").write_bytes(pickle.dumps((points, None)))
    history = History.load(tmp_path, "site", OutdoorDomain(tmp_path, "site", mode="outdoor").history_backend())
    assert history._visible_cloud() is not None


def test_defaults_are_not_shared():
    first, second = pickle.loads(_bytes()), pickle.loads(_bytes())
    first.elements["wall"].params.cut_out.append(1)
    assert second.elements["wall"].params.cut_out == []


def test_missing_required_field_is_not_invented():
    scene = pickle.loads(_bytes())
    del scene.elements["wall"].params.__dict__["thickness"]
    with pytest.raises(AttributeError):
        pickle.loads(pickle.dumps(scene)).elements["wall"].params.thickness


def test_geometry_of_the_old_scene():
    result = scene_geometry.compute_scene_geometry(pickle.loads(_bytes()))
    assert result.walls["wall"].length == pytest.approx(4.0)
