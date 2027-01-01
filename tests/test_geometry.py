"""Objects in metres to cells: exact where the grid allows it, refused where it would be wrong."""

import itertools
import math

import numpy as np
import pytest
from scipy import ndimage

from ac_fdtd import geometry
from ac_fdtd.boundaries import FACES
from ac_fdtd.cpml import AbsorbingBoundary
from ac_fdtd.geometry import (
    Baffle,
    Box,
    Cylinder,
    Disc,
    GeometryError,
    Membrane,
    Rect,
    Side,
    SolidBox,
    Sphere,
    build_geometry,
    lattice_dx,
)
from ac_fdtd.membrane import PrescribedVelocity
from ac_fdtd.scalar import ScalarFDTD

DX = 0.05
SIZE = (1.5, 1.3, 1.1)
CABINET = Box("cabinet", (0.4, 0.3, 0.2), (0.9, 0.9, 0.7), wall=0.1)


def _solid(*objects, size=SIZE, dx=DX, **options) -> np.ndarray:
    return build_geometry(size, dx, objects, **options).rigid_cells


def _problems(*objects, membranes=(), size=SIZE, dx=DX, **options) -> str:
    with pytest.raises(GeometryError) as caught:
        build_geometry(size, dx, objects, membranes, **options)
    assert str(caught.value) == "\n".join(caught.value.problems)
    return str(caught.value)


# -- the objects, against masks written by hand ----------------------------------------------------


def test_a_box_on_the_grid_is_exact():
    built = build_geometry(SIZE, DX, [CABINET])
    expected = np.zeros((30, 26, 22), dtype=bool)
    expected[8:18, 6:18, 4:14] = True
    expected[10:16, 8:16, 6:12] = False
    np.testing.assert_array_equal(built.rigid_cells, expected)
    (report,) = built.report.objects
    assert report.grid_volume == pytest.approx(report.volume, rel=1e-12)
    assert report.grid_area == pytest.approx(report.area, rel=1e-12)
    assert report.smallest == pytest.approx(2.0)
    assert built.report.warnings == () and built.report.size == pytest.approx(SIZE)


@pytest.mark.parametrize("count", [1, 2, 3, 5])
def test_open_faces(count):
    """Every set of open sides: no wall there, and the measures still exact."""
    for sides in itertools.combinations(Side, count):
        box = Box("b", CABINET.minimum, CABINET.maximum, 0.1, open_faces=sides)
        built = build_geometry(SIZE, DX, [box])
        cavity = [[10, 16], [8, 16], [6, 12]]
        for side in sides:
            cavity[side.axis][side.sign > 0] += 2 * side.sign  # through the wall
        expected = np.zeros((30, 26, 22), dtype=bool)
        expected[8:18, 6:18, 4:14] = True
        expected[tuple(slice(*span) for span in cavity)] = False
        np.testing.assert_array_equal(built.rigid_cells, expected)
        (report,) = built.report.objects
        assert report.grid_volume == pytest.approx(report.volume, rel=1e-12)
        assert report.grid_area == pytest.approx(report.area, rel=1e-12)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_cylinder_a_tube_and_a_sphere_hold_the_right_cells(axis):
    """Against the definition, cell by cell in metres, off the grid on purpose."""
    centre, radius, wall, span = (0.613, 0.557), 0.31, 0.12, (0.21, 0.88)
    x = [(np.arange(round(n / DX)) + 0.5) * DX for n in SIZE]
    across = [a for a in range(3) if a != axis]
    solid, tube, ball = (np.zeros((30, 26, 22), dtype=bool) for _ in range(3))
    for cell in np.ndindex(solid.shape):
        point = [x[a][i] for a, i in enumerate(cell)]
        r = math.dist([point[a] for a in across], centre)
        along = point[axis]
        solid[cell] = r < radius and span[0] < along < span[1]
        in_cap = along < span[0] + wall
        tube[cell] = solid[cell] and (r > radius - wall or in_cap)
        ball[cell] = math.dist(point, (0.7, 0.6, 0.5)) < 0.33
    np.testing.assert_array_equal(_solid(Cylinder("c", axis, centre, radius, span)), solid)
    capped = Cylinder("t", axis, centre, radius, span, wall, capped=(True, False))
    np.testing.assert_array_equal(_solid(capped), tube)
    np.testing.assert_array_equal(_solid(Sphere("s", (0.7, 0.6, 0.5), 0.33)), ball)


def test_curved_volumes_converge_and_staircase_areas_do_not():
    objects = [
        Sphere("ball", (0.5, 0.5, 0.5), 0.4),
        Cylinder("tube", 2, (0.5, 0.5), 0.4, (0.1, 0.9), wall=0.1, capped=(True, False)),
    ]
    for item in objects:
        report = build_geometry((1.0, 1.0, 1.0), 1.0 / 60.0, [item]).report.objects[0]
        assert report.grid_volume == pytest.approx(report.volume, rel=0.02)
        assert report.grid_area > 1.15 * report.area
    ball = build_geometry((1.0, 1.0, 1.0), 1.0 / 60.0, objects[:1]).report.objects[0]
    assert ball.grid_area / ball.area == pytest.approx(1.5, rel=0.03)


def test_a_centre_on_a_surface_is_air_whatever_the_rounding():
    """Surfaces through cell centres, at 200 places whose metres round one way or the other."""
    for i in range(3, 203):
        dx = 0.007
        block = SolidBox("b", ((i + 0.5) * dx, 0.0, 0.0), ((i + 3.5) * dx, dx, dx))
        solid = _solid(block, size=(210 * dx, dx, dx), dx=dx)
        assert np.flatnonzero(solid).tolist() == [i + 1, i + 2]


def test_objects_overlap_as_a_union():
    first, second = SolidBox("a", (0.1,) * 3, (0.6,) * 3), Sphere("b", (0.6,) * 3, 0.3)
    np.testing.assert_array_equal(_solid(first, second), _solid(first) | _solid(second))


def test_the_absorption_of_the_objects():
    """Each object's own on its cells, the last one's where they overlap, none on a membrane."""
    shelf = SolidBox("shelf", (0.8, 0.3, 0.2), (1.2, 0.9, 0.3))  # over the box's +x wall, partly
    pillar = SolidBox("pillar", (1.1, 0.0, 0.0), (1.3, 0.2, 0.2))
    membrane = Membrane("m", "cabinet", Side.X_MAX, (0.6, 0.5), Rect(0.2, 0.1))
    objects = [CABINET, shelf, pillar]
    given = {"cabinet": 0.36, "shelf": 0.75}
    built = build_geometry(SIZE, DX, objects, [membrane], cpml_cells=2, absorption=given)
    expected = np.zeros(built.grid.shape)
    expected[_solid(CABINET, cpml_cells=2)] = (1 - 0.8) / (1 + 0.8)
    expected[_solid(shelf, cpml_cells=2)] = (1 - 0.5) / (1 + 0.5)
    expected[18:20, 12:16, 11:13] = 0.0
    np.testing.assert_allclose(built.obstacle_admittance, expected, rtol=1e-12)
    np.testing.assert_array_equal(built.rigid_cells, _solid(*objects, cpml_cells=2))
    assert build_geometry(SIZE, DX, objects, absorption={"shelf": 0.0}).obstacle_admittance is None
    with pytest.raises(ValueError, match="not objects"):
        build_geometry(SIZE, DX, objects, absorption={"m": 0.1})
    with pytest.raises(ValueError, match="absorption must be in"):
        build_geometry(SIZE, DX, objects, absorption={"shelf": 1.1})


# -- the absorbing layer ---------------------------------------------------------------------------


def test_the_layer_pads_the_grid_and_moves_the_objects_and_the_points():
    absorbing = tuple(face for face in FACES if face != (2, 0))  # a rigid floor
    built = build_geometry(SIZE, DX, [CABINET], cpml_cells=6, absorbing=absorbing)
    assert built.grid.shape == (30 + 12, 26 + 12, 22 + 6)
    np.testing.assert_array_equal(built.rigid_cells[6:-6, 6:-6, :-6], _solid(CABINET))
    assert np.count_nonzero(built.rigid_cells) == np.count_nonzero(_solid(CABINET))
    assert built.to_grid((0.1, 0.2, 0.3)) == pytest.approx((0.4, 0.5, 0.3))
    assert built.grid.cell_index(built.to_grid((0.1, 0.2, 0.3))) == (8, 10, 6)
    with pytest.raises(ValueError, match="solid cell"):
        built.to_grid((0.45, 0.5, 0.5))
    for outside in ((-0.01, 0.5, 0.5), (0.5, 1.31, 0.5)):
        with pytest.raises(ValueError, match="outside the domain"):
            built.to_grid(outside)
    # What it says of itself is what the solver needs.
    boundary = AbsorbingBoundary.open_field(built.cpml_cells, faces=built.absorbing)
    ScalarFDTD(built.grid, rigid_cells=built.rigid_cells, absorbing_boundary=boundary)


def test_a_baffle_crosses_the_layer_unless_it_has_an_extent():
    whole, plate = Baffle("w", 1, (0.5, 0.6)), Baffle("p", 1, (0.5, 0.6), ((0.0, 1.5), (0.0, 1.1)))
    built = build_geometry(SIZE, DX, [whole], cpml_cells=4)
    expected = np.zeros(built.grid.shape, dtype=bool)
    expected[:, 14:16, :] = True
    np.testing.assert_array_equal(built.rigid_cells, expected)
    (report,) = built.report.objects
    assert report.volume is None and report.grid_volume == pytest.approx(1.5 * 0.1 * 1.1)
    assert report.grid_area == pytest.approx(2 * 1.5 * 1.1)  # its two sides, no edge
    limited = _solid(plate, cpml_cells=4)
    assert np.count_nonzero(limited) == 30 * 2 * 22 and not limited[:4].any()


# -- membranes -------------------------------------------------------------------------------------


@pytest.mark.parametrize("face", Side)
def test_a_membrane_on_each_side_of_a_box(face):
    across = [a for a in range(3) if a != face.axis]
    centre = [(0.65, 0.6, 0.45)[a] for a in across]
    membrane = Membrane("m", "cabinet", face, tuple(centre), Rect(0.2, 0.1))
    built = build_geometry(SIZE, DX, [CABINET], [membrane], cpml_cells=3)
    np.testing.assert_array_equal(built.rigid_cells, _solid(CABINET, cpml_cells=3))
    faces = built.membranes["m"]
    assert (faces.axis, faces.normal_sign) == (face.axis, face.sign)
    assert faces.area == pytest.approx(0.02) and faces.front.size == 8
    outer = [(8, 17), (6, 17), (4, 13)][face.axis][face.sign > 0] + 3
    for cells, plane in ((faces.front, outer + face.sign), (faces.back, outer - 2 * face.sign)):
        index = np.unravel_index(cells, built.grid.shape)
        assert set(index[face.axis]) == {plane}
        for a, c in zip(across, centre, strict=True):
            assert (index[a].mean() + 0.5 - 3) * DX == pytest.approx(c)
    (report,) = built.report.membranes
    assert report.thickness_cells == 2 and report.centre_offset == pytest.approx(0.0, abs=1e-12)
    assert report.grid_area == faces.area and built.report.warnings == ()


def test_the_report_of_a_disc_off_the_grid():
    membrane = Membrane("m", "cabinet", Side.X_MAX, (0.61, 0.44), Disc(0.13))
    built = build_geometry(SIZE, DX, [CABINET], [membrane])
    (report,) = built.report.membranes
    y, z = np.unravel_index(built.membranes["m"].front, built.grid.shape)[1:]
    centre = ((y.mean() + 0.5) * DX, (z.mean() + 0.5) * DX)
    assert report.centre_offset == pytest.approx(math.dist(centre, (0.61, 0.44)))
    assert report.area == pytest.approx(math.pi * 0.13**2)
    assert report.grid_area == y.size * DX**2
    off = abs(report.grid_area / report.area - 1.0) > 0.05
    assert off == any("area on the grid" in warning for warning in built.report.warnings)


def test_a_membrane_in_a_baffle_and_one_in_the_cap_of_a_tube():
    baffle = Baffle("wall", 0, (0.5, 0.6))
    built = build_geometry(
        SIZE, DX, [baffle], [Membrane("m", "wall", "-x", (0.6, 0.5), Disc(0.2))], cpml_cells=4
    )
    assert built.membranes["m"].normal_sign == -1
    tube = Cylinder("tube", 2, (0.6, 0.6), 0.4, (0.2, 0.9), wall=0.1, capped=(True, True))
    built = build_geometry(SIZE, DX, [tube], [Membrane("m", "tube", "+z", (0.6, 0.6), Disc(0.2))])
    assert built.report.membranes[0].thickness_cells == 2


SHAPES = {
    "cone": Disc(0.2, cone_depth=0.12),
    "cone and dome": Disc(0.2, cone_depth=0.12, dome_radius=0.08, dome_depth=0.05),
    "inverted dome": Disc(0.2, dome_radius=0.2, dome_depth=-0.1),
    "dome": Disc(0.2, dome_radius=0.2, dome_depth=0.1),
}


def _shaped(shape, face=Side.X_MAX, host=None, dx=0.025, **options):
    host = host or Box("cabinet", (0.4, 0.3, 0.2), (0.9, 0.9, 0.8), wall=0.05)
    centre = [c for a, c in enumerate((0.65, 0.6, 0.5)) if a != face.axis]
    membrane = Membrane("m", host.id, face, tuple(centre), shape)
    return build_geometry(SIZE, dx, [host], [membrane], **options)


def test_the_profile_of_a_shape_is_the_one_drawn_by_hand():
    """Along a radius: the edge, the middle of the cone, the foot, the middle of the dome."""
    r = np.array([0.2, 0.14, 0.08, 0.0]) / 0.025
    expected = {
        "cone": [0.0, 0.036, 0.072, 0.12],
        "cone and dome": [0.0, 0.06, 0.12, 0.07],
        "inverted dome": [0.0, 0.1 * math.sqrt(0.51), 0.1 * math.sqrt(0.84), 0.1],
        "dome": [0.0, -0.1 * math.sqrt(0.51), -0.1 * math.sqrt(0.84), -0.1],
    }
    for name, shape in SHAPES.items():
        found = shape.inwards(r, 0.0 * r, 0.025) * 0.025
        assert found == pytest.approx(expected[name], abs=1e-12), name


@pytest.mark.parametrize("face", Side)
@pytest.mark.parametrize("name", SHAPES)
def test_a_shaped_membrane_on_each_side_of_a_box(name, face):
    """The same faces as a flat one, moved along the axis by the profile: same area, same flow."""
    shape = SHAPES[name]
    flat, built = _shaped(Disc(0.2), face), _shaped(shape, face)
    faces, reference = built.membranes["m"], flat.membranes["m"]
    assert faces.area == reference.area and faces.front.size == faces.back.size
    across = [a for a in range(3) if a != face.axis]

    def columns(cells):
        index = np.array(np.unravel_index(cells, built.grid.shape))
        order = np.lexsort(index[across])
        return index[across][:, order], index[face.axis][order]

    places, wall = columns(reference.front)
    shifted, depth = columns(faces.front)
    np.testing.assert_array_equal(shifted, places)
    centre = [c for a, c in enumerate((0.65, 0.6, 0.5)) if a != face.axis]
    offsets = [(i + 0.5) - c / 0.025 for i, c in zip(places, centre, strict=True)]
    inwards = (wall - depth) * face.sign
    error = np.abs(inwards - shape.inwards(*offsets, 0.025))
    inner = np.hypot(*offsets) < 0.8 * 0.2 / 0.025  # a dome is steep at its edge
    assert np.all(error[inner] <= 0.5 + 1e-6)
    (report,) = built.report.membranes
    assert report.depth == pytest.approx(shape.depth)
    assert abs(report.grid_depth - report.depth) <= 0.025 and report.thickness_cells == 1


def test_no_shape_has_a_hole():
    """However steep, and whatever the thickness of the wall: the build looks for a way through."""
    rng = np.random.default_rng(1)
    for _ in range(150):
        radius = rng.uniform(0.06, 0.22)
        foot = rng.uniform(0.0, 0.9) * radius
        shape = Disc(radius, rng.uniform(0.0, 0.25), foot, rng.uniform(-0.12, 0.25))
        host = Box("cabinet", (0.4, 0.3, 0.2), (0.9, 0.9, 0.8), wall=rng.choice([0.025, 0.05]))
        built = _shaped(shape, host=host)
        assert built.membranes["m"].front.size == built.membranes["m"].back.size


def test_a_hole_in_a_shape_would_be_found():
    """What the test above relies on."""
    host = Box("cabinet", (0.4, 0.3, 0.2), (0.9, 0.9, 0.8), wall=0.05)
    membrane = Membrane("m", "cabinet", Side.X_MAX, (0.6, 0.5), SHAPES["cone and dome"])
    builder = geometry._Builder(SIZE, 0.025, 0, ())
    raster = builder.rasterise(host)
    plug = builder.plug(membrane, host, raster)
    rigid = np.zeros(builder.grid.shape, dtype=bool)
    rigid[raster.window] = raster.solid
    rigid[tuple(plug.opened.T)] = False
    rigid[tuple(plug.cells.T)] = True
    builder.check_leaks(host, raster, rigid, [plug])
    assert builder.problems == []
    rigid[tuple(plug.cells[0])] = False
    builder.check_leaks(host, raster, rigid, [plug])
    assert "leaks" in builder.problems[0]


def test_a_shape_the_grid_loses_is_a_warning():
    built = _shaped(Disc(0.2, dome_radius=0.2, dome_depth=0.005))
    assert any("0 m deep on the grid instead of 0.005" in text for text in built.report.warnings)
    assert _shaped(SHAPES["cone"]).report.warnings == ()


def test_shapes_that_are_refused():
    for wrong, text in (
        ({"cone_depth": -0.1}, "cone_depth must not be negative"),
        ({"dome_radius": 0.3}, "dome_radius must be from 0 to the radius"),
        ({"dome_depth": 0.1}, "a dome_depth needs a dome_radius"),
        ({"dome_radius": 0.1, "dome_depth": math.inf}, "dome_depth must be finite"),
        ({"cone_depth": 0.1, "dome_radius": 0.2}, "a cone needs a dome_radius smaller"),
    ):
        with pytest.raises(ValueError, match=text):
            Disc(0.2, **wrong)
    with pytest.raises(GeometryError, match="so deep that it touches cabinet"):
        _shaped(Disc(0.2, cone_depth=0.48, dome_radius=0.05))
    with pytest.raises(GeometryError, match="out of the domain"):
        _shaped(Disc(0.2, dome_radius=0.2, dome_depth=0.9))
    with pytest.raises(GeometryError, match="absorbing layer"):
        _shaped(Disc(0.2, dome_radius=0.2, dome_depth=0.6), cpml_cells=4)


def test_membranes_that_are_refused():
    def refused(face="+x", centre=(0.6, 0.45), shape=None, host="cabinet", others=(), **options):
        membrane = Membrane("m", host, face, centre, shape or Rect(0.2, 0.2))
        return _problems(CABINET, *others, membranes=[membrane], **options)

    assert "no object 'box'" in refused(host="box")
    assert "wider than its host" in refused(shape=Rect(0.2, 0.8))
    assert "wider than its host" in refused(centre=(1.1, 0.45))
    assert "out of the domain" in refused(centre=(0.05, 0.45))
    assert "out of the domain" in refused(centre=(3.0, 0.45))
    assert "not flat" in refused(shape=Rect(0.2, 0.4))  # onto the top and bottom walls
    assert "no cell centre" in refused(centre=(0.6, 0.45), shape=Rect(0.04, 0.04))
    assert "overlaps pillar" in refused(
        others=[SolidBox("pillar", (0.8, 0.5, 0.3), (0.95, 0.7, 0.6))]
    )
    assert "front of the plug is covered" in refused(
        others=[SolidBox("pillar", (0.9, 0.5, 0.3), (0.95, 0.7, 0.6))]
    )
    against_the_layer = (0.9, 1.3, 1.1)
    assert "absorbing layer" in refused(size=against_the_layer, cpml_cells=4)
    assert "domain boundary" in refused(size=against_the_layer)
    pillar = Cylinder("post", 2, (1.2, 0.6), 0.2, (0.2, 0.8), wall=0.1)
    assert "not flat" in refused(host="post", others=[pillar])
    two = [Membrane(n, "cabinet", "+x", (0.6, 0.45), Rect(0.1, 0.1)) for n in "ab"]
    assert "b: it overlaps a" in _problems(CABINET, membranes=two)


# -- what would be wrong ---------------------------------------------------------------------------


def test_all_the_problems_are_reported_at_once():
    text = _problems(
        SolidBox("far", (1.0, 1.0, 1.0), (1.6, 1.2, 1.1)),
        Sphere("dust", (0.51, 0.51, 0.51), 0.01),
        Box("thin", (0.42, 0.3, 0.2), (0.9, 0.9, 0.7), wall=0.02),
    )
    assert "far: 1.6 m along x is outside the domain" in text
    assert "dust: no cell centre" in text and "thin: the wall from 0.3" in text
    assert "used twice" in _problems(CABINET, CABINET)


def test_a_wall_of_a_fraction_of_a_cell_is_a_warning():
    box = Box("b", (0.4, 0.3, 0.2), (0.9, 0.9, 0.7), wall=0.08)
    warnings = build_geometry(SIZE, DX, [box]).report.warnings
    *walls, inside = warnings
    assert len(walls) == 6 and all("1.6 cells thick and becomes 2" in w for w in walls)
    assert "b: the volume inside is" in inside
    (warning,) = build_geometry((1.52, 1.3, 1.1), DX).report.warnings
    assert "1.5 m is simulated" in warning


def _leaks(tube: Cylinder, solid: np.ndarray) -> bool:
    """The oracle: a 6-connected region of air that is both in the tube and out of it."""
    regions, _ = ndimage.label(~solid)
    axis_cell = tuple(int(c / DX) for c in (*tube.centre, 0.5 * sum(tube.span)))
    return regions[axis_cell] == regions[0, 0, 0]


def _unchecked(item, size) -> np.ndarray:
    """The solid cells of an object, whatever is wrong with it."""
    builder = geometry._Builder(size, DX, 0, ())
    raster = builder.rasterise(item)
    solid = np.zeros(builder.grid.shape, dtype=bool)
    solid[raster.window] = raster.solid
    return solid


def test_a_closed_tube_never_leaks_without_being_refused():
    """One-cell round walls, at 300 places and sizes, ties with the cell centres included."""
    rng = np.random.default_rng(0)
    refused = 0
    for _ in range(300):
        # Multiples of a quarter of a cell: this is where the centres fall on the surfaces.
        a, b, radius = (
            float(rng.integers(low, high)) * DX / 4 for low, high in ((44, 52),) * 2 + ((16, 32),)
        )
        wall = float(rng.integers(4, 7)) * DX / 4
        tube = Cylinder("t", 2, (a, b), radius, (0.2, 0.8), wall, capped=(True, True))
        size = (1.2, 1.2, 1.0)
        try:
            solid = _solid(tube, size=size)
            assert not _leaks(tube, solid)
        except GeometryError as error:
            refused += 1
            assert "leaks" in str(error)
            assert _leaks(tube, _unchecked(tube, size))
    assert 0 < refused < 150


def test_the_side_of_an_open_tube_does_not_leak_without_being_refused():
    """Its ends are on walls of the room, so that there is no other way out."""
    rng = np.random.default_rng(1)
    refused = 0
    for _ in range(200):
        a, b, radius = (
            float(rng.integers(low, high)) * DX / 4 for low, high in ((44, 52),) * 2 + ((16, 32),)
        )
        axis = int(rng.integers(3))
        caps = [(False, False), (True, False), (False, True)][rng.integers(3)]
        tube = Cylinder("t", axis, (a, b), radius, (0.0, 1.2), DX, capped=caps)
        size = (1.2, 1.2, 1.2)
        solid = np.moveaxis(_unchecked(tube, size), axis, 2)
        try:
            build_geometry(size, DX, [tube])
            assert not _leaks(tube, solid)
        except GeometryError as error:
            refused += 1
            assert "its wall leaks" in str(error)
            assert _leaks(tube, solid)
    assert 0 < refused < 200


def test_a_cap_is_watched_when_the_other_end_is_open():
    tube = Cylinder("t", 0, (0.6, 0.6), 0.4, (0.2, 0.8), 0.1, capped=(True, False))
    builder = geometry._Builder((1.0, 1.2, 1.2), DX, 0, ())
    raster = builder.rasterise(tube)
    rigid = np.zeros(builder.grid.shape, dtype=bool)
    rigid[raster.window] = raster.solid
    builder.check_leaks(tube, raster, rigid, [])
    assert builder.problems == []
    rigid[4:6, 12, 12] = False  # through the cap
    builder.check_leaks(tube, raster, rigid, [])
    assert "along x" in builder.problems[0]


@pytest.mark.parametrize("gap", [0.0, 0.4, 1.0, 2.0])
def test_two_shaped_membranes_side_by_side_do_not_leak_between_them(gap):
    """At random places and directions in an infinite baffle: refused, or with no way through."""
    rng = np.random.default_rng(2)
    shapes = [
        Disc(0.1, cone_depth=0.06, dome_radius=0.03),
        Disc(0.08, dome_radius=0.08, dome_depth=0.04),
        Disc(0.06, dome_radius=0.06, dome_depth=-0.03),
    ]
    dx, outcomes = 0.0125, []
    for _ in range(60):
        one, other = (shapes[k] for k in rng.integers(3, size=2))
        y, z = 0.35 + rng.uniform(0, dx, 2)
        angle, distance = rng.uniform(0, 2 * math.pi), one.radius + other.radius + gap * dx
        place = (y + distance * math.cos(angle), z + distance * math.sin(angle))
        membranes = [
            Membrane("one", "wall", Side.X_MAX, (y, z), one),
            Membrane("other", "wall", Side.X_MAX, place, other),
        ]
        wall = Baffle("wall", 0, (0.15, 0.15 + dx * int(rng.integers(1, 4))))
        try:
            built = build_geometry((0.3, 0.7, 0.7), dx, [wall], membranes)
        except GeometryError as error:
            outcomes.append(False)
            assert "no wall between" in str(error) or "overlaps" in str(error)
            continue
        outcomes.append(True)
        regions, _ = ndimage.label(~built.rigid_cells)
        assert regions[0, 0, 0] != regions[-1, 0, 0]
    assert any(outcomes) == (gap > 0.0)
    assert all(outcomes) or gap < 2.0  # two cells apart, there is always a wall between them


def test_two_membranes_that_collide_are_refused_in_any_order():
    box = Box("b", (0.02, 0.02, 0.02), (0.18, 0.18, 0.18), wall=0.01)
    pair = [
        Membrane("x", "b", Side.X_MAX, (0.1, 0.1), Disc(0.05, cone_depth=0.04)),
        Membrane("y", "b", Side.Y_MAX, (0.12, 0.1), Disc(0.05, cone_depth=0.08)),
    ]
    for membranes in (pair, pair[::-1]):
        _problems(box, membranes=membranes, size=(0.2, 0.2, 0.2), dx=0.01)


def test_a_membrane_on_an_open_side_is_refused():
    box = Box("b", (0.4, 0.3, 0.2), (0.9, 0.9, 0.7), wall=0.1, open_faces=(Side.X_MAX,))
    tube = Cylinder("t", 0, (0.6, 0.5), 0.3, (0.4, 0.9), 0.1, capped=(True, False))
    for host in (box, tube):
        there = Membrane("m", host.id, Side.X_MAX, (0.6, 0.45), Rect(0.2, 0.2))
        assert "no wall on its side +x" in _problems(host, membranes=[there])
        behind = Membrane("m", host.id, Side.X_MIN, (0.6, 0.45), Rect(0.2, 0.2))
        assert build_geometry(SIZE, DX, [host], [behind]).membranes["m"].front.size == 16


def test_the_volume_inside_is_reported():
    box = build_geometry(SIZE, DX, [CABINET]).report.objects[0]
    assert box.air_volume == pytest.approx(0.3 * 0.4 * 0.3)
    assert box.grid_air_volume == pytest.approx(box.air_volume)
    sphere = build_geometry(SIZE, DX, [Sphere("s", (0.5,) * 3, 0.2)]).report.objects[0]
    assert sphere.air_volume is None and sphere.grid_air_volume is None


def test_a_cavity_the_grid_changes_or_loses():
    """The walls have whole cells, and the air between them has not."""
    wide = Box("b", (0.3, 0.3, 0.3), (0.3 + 0.1 + 0.23, 0.7, 0.7), wall=DX)
    warnings = build_geometry(SIZE, DX, [wide]).report.warnings
    assert warnings == (
        "b: the volume inside is +9 % off, 0.0225 m3 instead of 0.0207: use inner sizes that are "
        "multiples of dx",
    )
    port = Box("p", (0.3, 0.33, 0.3), (0.6, 0.47, 0.6), DX, (Side.X_MIN, Side.X_MAX))
    assert "no cell centre is in its cavity" in _problems(port)


def test_a_panel_that_loses_a_cell_is_a_warning():
    """Two cells thick, its surfaces on centres."""
    panel = SolidBox("panel", (0.525, 0.0, 0.0), (0.625, 1.3, 1.1))
    (warning,) = build_geometry(SIZE, DX, [panel]).report.warnings
    assert warning == "panel: along x it is 2 cells thick and becomes 1"


@pytest.mark.parametrize("width", [1.0, 1.01, 1.02, 1.025, 1.03, 1.04, 1.075])
def test_an_object_that_spans_the_domain_asked_spans_the_one_built(width):
    partition = SolidBox("w", (0.5, 0.0, 0.0), (0.6, width, 0.5))
    solid = build_geometry((1.1, width, 0.5), DX, [partition]).rigid_cells
    assert solid[10:12].all() and np.count_nonzero(solid) == 2 * solid[0].size


@pytest.mark.parametrize("cpml_cells", [0, 4])
def test_a_point_on_an_edge_of_the_domain_is_in_its_last_cell(cpml_cells):
    built = build_geometry(SIZE, DX, cpml_cells=cpml_cells)
    low, high = (built.grid.cell_index(built.to_grid(p)) for p in ((0.0, 0.0, 0.0), SIZE))
    assert low == (cpml_cells,) * 3
    assert high == tuple(n - cpml_cells - 1 for n in built.grid.shape)


def test_the_hole_of_a_cone_is_taken_off_its_host():
    box = Box("b", (0.02,) * 3, (0.18,) * 3, wall=0.03)
    cone = Membrane("m", "b", Side.X_MAX, (0.1, 0.1), Disc(0.05, cone_depth=0.02))
    plain = build_geometry((0.2,) * 3, 0.01, [box]).report.objects[0]
    built = build_geometry((0.2,) * 3, 0.01, [box], [cone])
    report = built.report.objects[0]
    hole = round((plain.grid_volume - report.grid_volume) / 0.01**3)
    assert 0 < hole < 3 * built.membranes["m"].front.size
    # This cone stays within the wall, so its own cells are still counted with it.
    assert round(report.grid_volume / 0.01**3) == np.count_nonzero(built.rigid_cells)
    assert report.grid_air_volume == plain.grid_air_volume


def test_a_wall_thinner_than_a_cell_is_refused():
    tube = Cylinder("t", 2, (0.6, 0.6), 0.4, (0.2, 0.8), wall=0.04)
    assert "round wall is 0.8 cells thick" in _problems(tube)


def test_wrong_arguments():
    for build in (
        lambda: SolidBox("b", (0.5, 0.0, 0.0), (0.4, 1.0, 1.0)),
        lambda: Box("b", (0.0,) * 3, (1.0,) * 3, wall=0.5),
        lambda: Box("b", (0.0,) * 3, (1.0,) * 3, wall=0.1, open_faces=("x+",)),
        lambda: Box("b", (0.0,) * 3, (1.0,) * 3, wall=0.1, open_faces=tuple(Side)),
        lambda: Cylinder("c", 3, (0.5, 0.5), 0.1, (0.0, 1.0)),
        lambda: Cylinder("c", 0, (0.5, 0.5), 0.1, (0.0, 1.0), wall=0.1),
        lambda: Cylinder("c", 0, (0.5, 0.5), 0.1, (0.0, 1.0), capped=(True, False)),
        lambda: Sphere("s", (0.5,) * 3, 0.0),
        lambda: Disc(-1.0),
        lambda: Rect(1.0, math.nan),
        lambda: Baffle("b", 0, (0.2, 0.2)),
        lambda: Membrane("m", "b", "front", (0.0, 0.0), Disc(0.1)),
        lambda: build_geometry(SIZE, 0.0),
        lambda: build_geometry((1.0, 1.0, math.inf), DX),
        lambda: build_geometry(SIZE, DX, cpml_cells=-1),
        lambda: build_geometry(SIZE, DX, cpml_cells=2, absorbing=((3, 0),)),
        lambda: lattice_dx(0.0),
        lambda: lattice_dx(1000.0, [0.0]),
    ):
        with pytest.raises(ValueError):
            build()


def test_lattice_dx():
    coarsest = 343.0 / (8 * 2000.0)
    assert lattice_dx(2000.0) == coarsest
    assert lattice_dx(2000.0, [0.018]) == 0.018
    assert lattice_dx(2000.0, [0.05]) == pytest.approx(0.05 / 3)
    dx = lattice_dx(2000.0, [0.018, 0.03])
    assert dx == pytest.approx(0.006)
    for impossible in ([0.018, 0.0251], [0.004]):
        with pytest.raises(ValueError, match="no dx between"):
            lattice_dx(2000.0, impossible)


# -- with a solver ---------------------------------------------------------------------------------


def test_a_closed_box_compresses_its_air_by_the_volume_the_membrane_sweeps():
    """The textbook stiffness of a closed box, rho c^2 Sd x / V, in an open field. The scheme keeps
    the mass of air exactly, so any leak, wrong area or wrong volume shows, to round-off."""
    membrane = Membrane("woofer", "cabinet", Side.X_MAX, (0.6, 0.45), Disc(0.13))
    built = build_geometry(SIZE, DX, [CABINET], [membrane], cpml_cells=5)
    inside = np.zeros(built.grid.shape, dtype=bool)
    inside[5 + 10 : 5 + 16, 5 + 8 : 5 + 16, 5 + 6 : 5 + 12] = True
    _check_stiffness(built, "woofer", inside)


@pytest.mark.parametrize("name", SHAPES)
def test_a_shaped_membrane_compresses_the_air_that_is_left_behind_it(name):
    """As the flat one, with the volume that the cone takes from the box, or the dome adds."""
    built = _shaped(SHAPES[name], dx=0.05, cpml_cells=5)
    regions, _ = ndimage.label(~built.rigid_cells)  # of air that touches
    inside = regions == regions[5 + 9, 5 + 7, 5 + 5]  # a corner of the box
    assert not inside[0, 0, 0]
    _check_stiffness(built, "m", inside)


def _check_stiffness(built, name, inside):
    boundary = AbsorbingBoundary.open_field(built.cpml_cells, faces=built.absorbing)
    solver = ScalarFDTD(built.grid, rigid_cells=built.rigid_cells, absorbing_boundary=boundary)
    faces = built.membranes[name]
    velocity = 0.1 * np.random.default_rng(0).random(200)
    solver.add_membrane(faces, PrescribedVelocity(velocity, solver.dt))
    solver.run(200)
    volume = np.count_nonzero(inside) * built.grid.dx**3
    displacement = velocity.sum() * solver.dt
    stiffness = solver.medium.density * solver.medium.sound_speed**2 * faces.area / volume
    assert solver.p[inside].mean() == pytest.approx(-stiffness * displacement, rel=1e-10)
