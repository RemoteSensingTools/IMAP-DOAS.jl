# Visible constants of the columnar product. Run TOMLs override the defaults
# read in `product_output`; the rest fix the product layout and its version.

"""Version of the columnar product layout (names, axes, types, encodings). Raise it with every
change of the declared description that a reader can notice; `schema_sha256` identifies the exact schema."""
const COLUMNAR_SCHEMA_VERSION = "1.2.0"
"""
Polarization of SIF in mW m-2 sr-1 nm-1 in a product: the unit conversion keeps
the polarization of the scene radiance, and OCO L1B measures one linear
polarization. The K I line radiance (`potassium_area_mw_m2_sr`) states the same.
"""
const POLARIZATION_NOTE = "In the polarization the scene radiance represents (OCO L1B: one linear polarization; " *
                          "the total intensity of unpolarized SIF is twice this)."
"""Product version written as `product_version` (ACDD)."""
const COLUMNAR_PRODUCT_VERSION = "IMAP-DOAS columnar 1"
"""Metadata conventions the product follows (global `Conventions`)."""
const COLUMNAR_CONVENTIONS = "CF-1.10, ACDD-1.3"

"""Separator between name components: `<fit group>__<field>`, `column_ratios__<id>__<field>`.
Recipe IDs may contain '.', '+' and '_', but not this separator."""
const COLUMNAR_NAME_SEPARATOR = "__"
"""Joins the windows of a fit group into its name (`a+b`), as the HDF5 product does."""
const FIT_GROUP_SEPARATOR = "+"
"""Spectrum of a scene that columnar products hold (they hold one per scene)."""
const COLUMNAR_FIT_INDEX = 1
"""`date_created`: ISO 8601 UTC to the second (fixed length, so that headers differ only in its digits)."""
const COLUMNAR_DATE_FORMAT = Dates.DateFormat("yyyy-mm-ddTHH:MM:SS\\Z")
"""Row dimension of the main columnar product (one row per acquisition slot)."""
const COLUMNAR_ROW_DIMENSION = "sounding"
"""Row dimension of the sampled-spectra table."""
const SPECTRA_ROW_DIMENSION = "spectrum"
"""Variable in the spectra table holding the 0-based main-product row of each spectrum."""
const SPECTRA_ROW_INDEX_VARIABLE = "sounding_row"
"""Per-spectrum bitmask saying why a spectrum was kept (see `SPECTRA_SELECTION_BITS`)."""
const SPECTRA_SELECTION_VARIABLE = "selection_reason"
"""Suffix that turns a main product path (`orbit.nc`) into its spectra table (`orbit.spectra.nc`)."""
const SPECTRA_FILE_TAG = "spectra"
"""Variable attribute holding the HDF5 sounding-product path of a column (`{window}`, `{column}`
stand for the window or column-product ID along the variable's window or column axis)."""
const COLUMNAR_PATH_ATTRIBUTE = "hdf5_path"

# Dimension (and coordinate) suffixes of a fit group `g`, plural so that they
# differ from the variables: `g__states` (retrieved state, its coordinate the
# state names), `g__states_true` (second state axis of averaging kernels),
# `g__state_pairs` (packed covariance), …
const STATE_SUFFIX = "states"
const STATE_TRUE_SUFFIX = "states_true"
const STATE_PAIR_SUFFIX = "state_pairs"
const NONLINEAR_SUFFIX = "nonlinear_states"
const WINDOW_SUFFIX = "windows"
const PIXEL_SUFFIX = "pixels"
const COLUMN_PRODUCT_SUFFIX = "column_products"
"""Sounding-level groups of the HDF5 product that become `<prefix>__<id>__<field>` columns."""
const COLUMN_RATIO_PREFIX = "column_ratios"
const CLOUD_SCREEN_PREFIX = "cloud_screen"

"""Paths of a fit group in the HDF5 product that the columnar product leaves out on purpose,
because the sounding-level column of the same name holds the same value."""
const DUPLICATED_FIT_PATHS = ("frame", "footprint", "sounding_id", "is_fire")
"""Fit-group paths of the HDF5 product that columnar products do not store: the scene's tabulated
SIF shape (`continuum_sif_shape/<window>/…`, fine-grid samples of the scene input), which
`<group>__continuum_scene_sif_shape` flags instead."""
const HDF5_ONLY_FIT_PATHS = ("continuum_sif_shape",)
"""Codes of `<group>__continuum_scene_sif_shape`: the fit used no tabulated SIF shape from the scene input
(a flat or recipe shape, see `continuum_windows_toml`), or used one (stored only in the HDF5 product)."""
const SCENE_SIF_SHAPE_NONE = 0x00
const SCENE_SIF_SHAPE_TABULATED = 0x01
const SCENE_SIF_SHAPE_MEANINGS = ("none", "tabulated_by_scene")    # codes 0, 1
"""Continuum levels in the product (`continuum_<label>_*`): label, field of the fit's continuum and long-name suffix."""
const CONTINUUM_TERMS = (("no_sif", :no_sif, ""), ("with_sif", :with_sif, " with the fitted SIF added"))
"""Global attribute naming the fit groups of the product (`<group>__…` variables), in description order."""
const FIT_GROUPS_ATTRIBUTE = "fit_groups"

"""Byte bound of one in-memory row batch (rows × row bytes); larger rows get fewer rows per batch."""
const COLUMNAR_BATCH_MAX_BYTES = 64 << 20

# Enumerations stored as UInt8 codes 0…n-1 (`flag_values`/`flag_meanings`); 255 is fill.
"""Scene states of a sounding: prepared, or the reason it was not fitted (`InvalidSounding`)."""
const SCENE_STATUS_MEANINGS = ("ready", "missing_id", "l1_quality", "invalid_meteorology", "invalid_geometry",
    "solar_zenith_limit", "invalid_velocity", "invalid_continuum", "incompatible_surface_pressure",
    "incompatible_effective_oxygen_pressure", "effective_oxygen_spectroscopy_outside_table",
    "negative_effective_oxygen_optical_depth", "empty_oco_subcolumn")
"""SIF product reasons besides the fit statuses (`sif_quality`, screened fits)."""
const SIF_REASON_MEANINGS = ("not_requested", "fire", "usable", "potassium_candidate", "potassium_spike_ambiguous",
                             "not_accepted")
"""Potassium-screen outcomes (`potassium_detection.jl`)."""
const SCREEN_STATUS_MEANINGS = ("fit_failed", "insufficient_support", "not_detected", "spike_ambiguous", "candidate")
"""Column-ratio outcomes and operand states besides the fit statuses (`column_ratios.jl`)."""
const RATIO_STATUS_MEANINGS = ("ok", "fit_unavailable", "invalid_column")
const RATIO_OPERAND_MEANINGS = ("skipped", "missing_column")
"""IDP cloud-screen outcomes (`idp_cloud`)."""
const CLOUD_STATUS_MEANINGS = ("fit_failed", "solar_zenith_limit", "classified", "unavailable")
"""Cloud classes (`cloud_screen__category`, one meaning per stored code). Outcomes of `idp_cloud` other
than `classified` are classes of their own, with their IDP category (HDF5 `cloud_screen/category`)."""
const CLOUD_UNCLASSIFIED_CATEGORIES = (fit_failed=-1, solar_zenith_limit=-2, unavailable=-127)
"""Classes of classified soundings by IDP category: 0 cloudy by the O2 ratio; 1-3 by the CO2 and H2O
ratio bands (3 nearest 1, the clearest); -2 on a band edge (the HDF5 category also uses -2 for the solar
zenith limit)."""
const CLOUD_CLASSIFIED_CLASSES = ("cloudy_by_oxygen_ratio" => 0, "idp_category_1" => 1, "idp_category_2" => 2,
                                  "idp_category_3" => 3, "on_category_threshold" => -2)
"""The `idp_cloud` outcome whose category is a class of its own."""
const CLOUD_CLASSIFIED_STATUS = :classified


"""Flag meanings of 0/1 product flags."""
const BOOLEAN_FLAG_MEANINGS = ("false", "true")

#### Spectra sampling

"""Bits of `selection_reason`: kept by the systematic frame sample, by failed acceptance, by χ²,
or because the sounding was taken in a target or calibration mode."""
const SPECTRA_SELECTION_BITS = (systematic=0x01, not_accepted=0x02, chi2=0x04, special_mode=0x08)
"""Default spectra sampling: every Nth frame of each footprint (≈1 % of soundings)."""
const SPECTRA_DEFAULT_EVERY_NTH_FRAME = 100
"""Footprints of a frame are sampled at frames staggered by N ÷ this, not all at one along-track time
(the 8 OCO footprints)."""
const SPECTRA_FOOTPRINT_STAGGER_DIVISOR = OCO_FOOTPRINTS
"""Default reduced χ² above which a fit's spectra are candidates. Orbit 58704a: median 0.93,
99th percentile 1.54, so about 0.5 % of fits exceed 2."""
const SPECTRA_DEFAULT_CHI2_THRESHOLD = 2.0
"""Default cap on spectra kept per product for failed or high-χ² fits (outside the systematic sample).
The kept ones are those with the smallest `spectra_selection_hash(sounding_id)`: a deterministic,
order-independent subsample."""
const SPECTRA_DEFAULT_TRIGGERED_CAP = 1000

"""SplitMix64 constants (Steele, Lea & Flood 2014) of `spectra_selection_hash`."""
const SPLITMIX64_INCREMENT = 0x9e3779b97f4a7c15
const SPLITMIX64_MULTIPLIERS = (0xbf58476d1ce4e5b9, 0x94d049bb133111eb)

"""Version of the prior-audit attributes written into columnar products."""
const COLUMNAR_PRIOR_AUDIT_VERSION = 1

"""Default rows per columnar write batch and concurrent writing tasks."""
const COLUMNAR_DEFAULT_BATCH_ROWS = 256
const COLUMNAR_DEFAULT_WRITER_TASKS = 4
"""Batches waiting for a writer task, per task. The calling task blocks while the queue is full, so at
most (this + 1) × writer_tasks + 1 batches are held: their soundings' records and fit results, about 81 kB
per sounding for the four-window OCO recipe (≈ 21 MB per batch of 256 rows, ≈ 270 MB with 4 tasks)."""
const COLUMNAR_QUEUED_BATCHES_PER_TASK = 2
"""Optional content production runs leave out unless `product.omit` is given: the per-row prior trace is
recipe-derived provenance (kept available with `omit = []`)."""
const COLUMNAR_DEFAULT_OMIT = ("prior_trace",)
"""Heap bytes one assembled row may allocate (test bound; row assembly is meant not to allocate per row)."""
const COLUMNAR_ROW_ALLOCATION_BOUND_BYTES = 0

"""With `product.violation_soundings = true`, the rows and sounding IDs of at most this many soundings
behind schema violations (the smallest rows) are recorded in the product."""
const VIOLATION_SOUNDINGS_CAP = 1000
"""At most this many example messages per column are kept for the violation report."""
const VIOLATION_EXAMPLES = 3

"""Global attribute holding the per-window continuum metadata (TOML; the HDF5 product's `continuum_windows/<window>`)."""
const CONTINUUM_WINDOWS_ATTRIBUTE = "continuum_windows_toml"
"""Run attributes describing the HDF5 product's layout, left out of columnar products (they state their own
`matrix_convention`)."""
const HDF5_LAYOUT_ATTRIBUTES = ("matrix_storage_order",)

"""Path of the L1B sounding-ID grid, used only to count slots before a native run."""
const OCO_L1B_SOUNDING_ID_PATH = "SoundingGeometry/sounding_id"

"""Run attributes holding local file paths; the columnar product keeps only their file names
(the SHA-256 attributes identify the content)."""
const LOCAL_PATH_ATTRIBUTES = ("l1b", "met", "scene", "recipe_path", "recipe_directory", "detector_pixel_map_file",
                               "solar_band_paths", "sequence_continued_from")

#### L1B fields (writers/l1b.jl)

"""Product time units (CF): UTC seconds since 1970-01-01, without leap seconds (calendar `standard`)."""
const COLUMNAR_TIME_UNITS = "seconds since 1970-01-01 00:00:00"
"""Format of OCO L1B time strings (`sounding_time_string`)."""
const OCO_TIME_FORMAT = Dates.DateFormat("yyyy-mm-ddTHH:MM:SS.sss\\Z")
"""Fill value of OCO L1B geometry datasets, and the fills of its integer datasets; read as the product's fill."""
const OCO_L1B_FILL = -999999
const OCO_L1B_INTEGER_FILLS = (OCO_L1B_FILL, -127)
"""Seconds field of an L1B time within a leap second, and the second it is read as before adding one."""
const OCO_LEAP_SECOND_FIELD = ":60."
const OCO_LAST_ORDINARY_SECOND_FIELD = ":59."
"""OCO L1B sounding IDs: their grid is the grid of every sounding-level field."""
const OCO_SOUNDING_ID_DATASET = "SoundingGeometry/sounding_id"
"""Spectral bands of OCO L1B footprint datasets."""
const OCO_BANDS = 3
"""OCO L1B dataset holding the orbit number."""
const OCO_ORBIT_DATASET = "Metadata/StartOrbitNumber"
"""Band whose footprint vertices bound latitude and longitude (1: O₂ A-band, the band the retrievals fit)."""
const OCO_FOOTPRINT_VERTEX_BAND = 1
"""Vertices of an OCO footprint, and the dimension that holds them."""
const OCO_FOOTPRINT_VERTICES = 4
const VERTEX_DIMENSION = "vertices"
const FOOTPRINT_VERTEX_COMMENT = "CF cell bounds: the four footprint vertices of L1B band 1 (O2), counterclockwise seen " *
    "from above (the L1B order, reversed where it is clockwise); latitude and longitude are the mean of the three band " *
    "footprint centres, band co-registration about 0.1 km; fill where the L1B vertices are fill; longitudes are as in the L1B " *
    "(a footprint across the antimeridian has vertices near +180 and -180)"
"""How the L1B azimuths are measured (checked against the solar position on orbit 58704a)."""
const AZIMUTH_COMMENT = "clockwise from local north, as the CF standard name defines"
"""Half a turn in degrees: longitudes differ by at most this across the antimeridian."""
const HALF_TURN_DEGREES = 180
"""
Two-letter OCO acquisition modes (L1B `sounding_operation_mode`), stored as codes 0…n-1: the list of the OCO-2
L1B `Metadata/OperationMode` description, and the OCO-3 snapshot area map (AM).
"""
const OCO_OPERATION_MODES = ("GL", "ND", "TG", "DS", "LS", "SS", "BS", "NP", "GP", "TP", "DP", "LP", "SP", "BP",
                             "XS", "XP", "MS", "MP", "SB", "AM")
const OPERATION_MODE_COMMENT = "codes of the L1B Metadata/OperationMode legend: GL glint, ND nadir, TG target, XS transition, " *
    "the others calibration and special modes; AM is the OCO-3 snapshot area map; operation_mode_substituted marks " *
    "soundings given the granule mode because their own entry was undecodable, and the global attribute " *
    "l1b_operation_mode_substituted_soundings counts them in the input L1B granule"
"""Glint and nadir science modes; every other mode (target, calibration, transition) is special and its spectra are always kept."""
const ORDINARY_OPERATION_MODES = ("GL", "ND")
"""Meanings of L1B `sounding_land_water_indicator` values 0…3."""
const LAND_WATER_MEANINGS = ("land", "water", "unused", "mixed_land_water")
"""
Bits of the OCO L1B `sounding_qual_flag` (its Description legend; all bits 0 is a valid sounding).
The legend names bits 18, 25 and 37 ambiguously; they follow its O₂, weak-CO₂, strong-CO₂ order.
"""
const OCO_L1B_QUALITY_BITS = ((0, "failed_geolocation"), (1, "invalid_time"), (2, "invalid_ephemeris"), (3, "invalid_attitude"),
    (4, "calibration_door_closed_in_science_mode"), (16, "failed_o2_radiometric_calibration"),
    (17, "failed_weak_co2_radiometric_calibration"), (18, "failed_strong_co2_radiometric_calibration"),
    (19, "invalid_frame_engineering_input"), (20, "invalid_o2_engineering_input"), (21, "invalid_weak_co2_engineering_input"),
    (22, "invalid_strong_co2_engineering_input"), (23, "invalid_o2_offset_and_multiplier"),
    (24, "invalid_weak_co2_offset_and_multiplier"), (25, "invalid_strong_co2_offset_and_multiplier"),
    (26, "invalid_o2_focal_plane_position"), (27, "invalid_weak_co2_focal_plane_position"),
    (28, "invalid_strong_co2_focal_plane_position"), (29, "o2_radiance_exceeds_max"), (30, "weak_co2_radiance_exceeds_max"),
    (31, "strong_co2_radiance_exceeds_max"), (32, "o2_radiance_wrapped"), (33, "weak_co2_radiance_wrapped"),
    (34, "strong_co2_radiance_wrapped"), (35, "o2_radiance_declock_failed"), (36, "weak_co2_radiance_declock_failed"),
    (37, "strong_co2_radiance_declock_failed"))
"""CF auxiliary coordinates of every per-sounding variable, and the variables that are coordinates or their bounds."""
const L1B_AUXILIARY_COORDINATES = ("time", "latitude", "longitude")
const L1B_COORDINATE_VARIABLES = ("time", "latitude", "longitude", "latitude_bounds", "longitude_bounds")

#### Product catalog (writers/catalog.jl)

"""Row dimension of the catalog: one row per product (per orbit for orbit runs)."""
const CATALOG_ROW_DIMENSION = "product"
"""Catalog fill of counts and the orbit the product does not give."""
const CATALOG_INT_FILL = RetrievalIO.default_fill(Int64)
"""Version of the catalog layout; raise it with every change of its variables."""
const CATALOG_VERSION = "1.0.0"
"""How the SHA-256 of a Zarr store (a directory) is formed."""
const CATALOG_TREE_HASH = "a file's SHA-256; for a Zarr store, the SHA-256 of the lines '<path> <SHA-256 of the file>\\n' " *
    "of all its files, paths relative to the store and sorted"
"""Product attributes the catalog carries as text: software and input identity."""
const CATALOG_PROVENANCE_ATTRIBUTES = ("package", "julia_version", "software_source_hash_scheme", "imapdoas_source_sha256",
    "optimal_estimation_source_sha256", "atmospheric_absorption_source_sha256", "l1b_sha256", "met_sha256", "scene_sha256",
    "recipe_sha256")
const CATALOG_TIME_ATTRIBUTES = Dict{String,Any}("units" => COLUMNAR_TIME_UNITS, "calendar" => "standard")
"""Variable attributes of the catalog."""
const CATALOG_ATTRIBUTES = Dict{String,Dict{String,Any}}(
    "time_start" => merge(CATALOG_TIME_ATTRIBUTES, Dict{String,Any}("long_name" => "earliest sounding time of the written rows")),
    "time_end" => merge(CATALOG_TIME_ATTRIBUTES, Dict{String,Any}("long_name" => "latest sounding time of the written rows")),
    "latitude_min" => Dict{String,Any}("units" => "degrees_north", "long_name" => "southernmost footprint vertex (or sounding) latitude"),
    "latitude_max" => Dict{String,Any}("units" => "degrees_north", "long_name" => "northernmost footprint vertex (or sounding) latitude"),
    "longitude_min" => Dict{String,Any}("units" => "degrees_east",
        "long_name" => "westernmost footprint vertex (or sounding) longitude; greater than longitude_max across the antimeridian"),
    "longitude_max" => Dict{String,Any}("units" => "degrees_east", "long_name" => "easternmost footprint vertex (or sounding) longitude"),
    "orbit" => Dict{String,Any}("long_name" => "L1B orbit (Metadata/StartOrbitNumber)", "units" => "1"),
    "rows_fitted" => Dict{String,Any}("long_name" => "written rows with a fit of any fit group", "units" => "1"),
    "rows_accepted" => Dict{String,Any}("long_name" => "written rows with an accepted fit of any fit group", "units" => "1"))
