"""Pixel topology and population transport on the registered reference grid."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from g6_reference import domain, section_flux
from g6_reference_check import archive_controls


def test_sealed_pixels_and_diagonal_link_graph():
    core=np.ones((32,32),bool)
    core[:,8]=False
    core[12,9]=False
    core[13,10]=False
    core[17,25]=False
    solid,active,spans=domain(core,1)
    assert spans and active[17,10]
    assert not solid[21,25] and not active[21,25]
    sf,af,_=domain(core,2)
    np.testing.assert_array_equal(sf,solid.repeat(2,0).repeat(2,1))
    np.testing.assert_array_equal(af,active.repeat(2,0).repeat(2,1))


def test_all_face_population_transfers_with_solid_and_nonperiodic_wall():
    dirs=[(i,j) for i in (-1,0,1) for j in (-1,0,1)]
    masks=np.array([[1,1,1],[1,0,1],[0,1,1]],bool)
    before=np.arange(5*5*9,dtype=float).reshape(5,5,9)/1000
    class Blocks:
        def iterate(self, ghost_layers):
            return iter([{"tmp":before}])
    sc=SimpleNamespace(boundary_handling=SimpleNamespace(stencil=dirs),data_handling=Blocks(),
                       _tmp_arr_name="tmp")
    observed=section_flux(sc,masks,{"inward_exchange":{"UBB":.5,"FixedDensity":-.35}})
    expect=[.5,0.,0.,.35]
    for x in range(2):
        for j,(dx,dy) in enumerate(dirs):
            if dx!=1: continue
            for y in range(3):
                if 0<=y+dy<3 and masks[x,y] and masks[x+1,y+dy]:
                    expect[x+1] += before[x+1,y+1,j]-before[x+2,y+dy+1,dirs.index((-1,-dy))]
    np.testing.assert_allclose(observed,expect)


def test_archived_sampled_parabola():
    controls=archive_controls()
    assert abs(controls["slit_sampled_K"]-4.515625)<1e-10
    assert abs(controls["slit_fraction_difference"])<1e-4
    assert .02754 < controls["historical_B_density_jump"] < .02756
