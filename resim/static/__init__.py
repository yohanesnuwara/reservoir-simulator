"""resim.static: tools to build a static reservoir model from raw data, for any field.

    grdecl     read / write Eclipse corner-point grids and cell properties
    surfaces   depth surfaces on a seismic lattice (read, sample, blank fault gaps, refill)
    polygons   map-view polygons: read, point-in-polygon, segment crossing, mean strike
    gridding   corner-point grid from surfaces and fault polygons (vertical pillars), fault blocks
    las        LAS 2.0 well logs

Nothing here names a field: a case's own scripts pass its files and choices in. Nothing here is used
by the simulator itself, so a change here never changes a simulation result.
"""
