# Gas and isotopologue absorbers

Bind an absorber to its spectroscopy source and use the same selection in a
window's fixed gases or a fitted gas state. `Gas(:CO2)` represents the whole
molecule. `Isotopologue(:CO2, 2)` selects HITRAN local isotope 2 of CO₂.
`Isotopologue(:CO2, :main)` selects local isotope 1. Julia resolves these
selectors with AtmosphericAbsorption.

```julia
major = Isotopologue(:CO2, :main)
minor = Isotopologue(:CO2, 2)
scale = State(:minor_scale, GasScale(); species=minor, lower=0.0, upper=3.0)
window = Window(:co2; range_nm=(1612.0, 1614.0),
                fixed_gases=(major,), states=(:minor_scale,))
lines = HitranLines("co2.par"; edition="2024")
model = RetrievalModel((window, scale); spectroscopy=Dict(major=>lines, minor=>lines))
```

The canonical keys from `gas_id` are `CO2`, `CO2:1` and `CO2:2`. A prepared scene
uses the same keys under `prior_vmr`, `optical_depth`, `cross_section_cm2` and
`broadener_vmr`, as appropriate for the source. `prior_vmr/CO2:2` stores the
actual dry-air mole fraction of that isotopologue. A pressure-limited or
whole-column gas scale multiplies its own profile as usual. Other existing
prepared profile names remain valid.

In TOML a gas selection is a canonical key or an inline table.

```toml
[windows.co2]
range_nm = [1612.0, 1614.0]
fixed_gases = ["CO2:1"]
states = ["minor_scale"]

[states.minor_scale]
kind = "scale"
species = { molecule = "CO2", isotope = 2 }
mean = 1.0
sigma = 0.5
upper = 3.0

[spectroscopy."CO2:1"]
source = "hitran"
file = "co2.par"
edition = "2024"

[spectroscopy."CO2:2"]
source = "hitran"
file = "co2.par"
edition = "2024"
```

## Line strengths and gas columns

HITRAN line intensities include each isotope's terrestrial reference abundance.
With whole-molecule HITRAN spectroscopy, the model multiplies the combined
cross section by the whole-molecule column. With an explicit isotope, the
model selects its lines and divides their intensities by its positive
terrestrial reference abundance. It then multiplies the resulting cross
section per isotope molecule by that isotope's actual column, obtained from
its dry-air mole fraction and the dry-air column in each layer. For prepared
cross sections, supply values already expressed per isotope molecule. For
prepared optical depths, supply the isotope's complete reference vertical
optical depth. Prepared data allow the same retrieval to use spectroscopy
with a different laboratory definition of reference intensity.

At terrestrial composition, summing the separate isotope optical depths
recovers the whole-molecule optical depth for the same lines, thermodynamic
state and broadening. A window may contain distinct isotopes of one molecule
or the whole molecule. The model rejects including both because the aggregate
cross section already includes the isotope's transitions. Unclassified
cross-section models and ABSCO tables use whole-molecule bindings. To use
an isotope-specific lookup table, provide its per-isotope cross sections
through the prepared data interface.

Native OCO HITRAN runs require the actual isotope VMR in `[oco.gas_vmr]` under
its quoted canonical key. They use the parent molecule's total moist-air VMR
for HITRAN self broadening. Supply the parent's dry-air VMR too when native
OCO has no default for it. Declaring this background is independent of
including the parent's opacity in the window.

A retrieval product records each isotope's HITRAN molecule and local ID as
global attributes, and for a HITRAN line source it records the reference
abundance and file hash.
