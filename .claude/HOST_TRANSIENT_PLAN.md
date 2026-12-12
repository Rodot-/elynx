# Host galaxies and transients: comparison with SCOTCH and plan (issue #61)

Status: built on branch host-transient-links (PR #63), 2026-12-12. User's decisions (2026-12-11): #29 folded
in; SCOTCH fits where samples are small, GHOST grids for common classes; Mannucci metallicity; host-dependent
transient properties included; off for old run files, on in TRAIN_04; start now.

## What was built (2026-12-12)

- `hosts.class_models: true` + `host_model` in every class file (docs/hosts.md). SCOTCH formulas checked against
  the TeX source (arXiv 2206.02815v3): Eq. 2 (x1-mass), 3-4 (Iax/91bg tapers), 5-6 (II/Ibc), 7-8 (Ic/IcBL Z),
  9 (SLSN; second case made continuous: exp(-(logM-10)) instead of exp(-(logM-3))), 10 (TDE).
- Metallicity: Mannucci+2011 Eq. 2 (= Mannucci+2010 Eq. 2 for mu_0.32 >= 9.5, 8.93+0.51(mu-10) below); checked
  in both TeX sources. Garn & Best 2010 attenuation (their Table, mass row 0.91/0.77/0.11/-0.09) for dust_mass.
- Hubble sizes for offsets: quadratic log-log fit, 65,154 exact COSMOS2020-GalSim matches, coef
  (-0.5711, 0.9478, -0.3612), median ratio 0.43.
- Not done: GHOST grids (GHOST has photometry only, no mass/SFR; SCOTCH used it for HOSTLIB matching, not
  weights) -> the common classes use SCOTCH's formulas; DES SN Ia KDE and sGRB KDE -> Sullivan A+B and mass;
  brightest-region placement (needs pixel light; with host images); bulge/disk (COSMOS2020 has none);
  `elynx hosts prepare` not needed (derived columns take milliseconds at load).
- User (2026-12-12, PR #63): GHOST matching -> separate issue #67; TDE: keep mass weighting, green valley -> issue #68.


SCOTCH = Lokken et al. 2023, MNRAS 520, 2887 (arXiv:2206.02815), "Simulated Catalog of Optical Transients
and Correlated Hosts". Read from the arXiv HTML (v3). The exact equations in its Section 6 must be
checked against the paper's TeX source before they are coded; this file only records their shape.

## How SCOTCH does it

- **Galaxies:** cosmoDC2, a simulated catalogue (about 40 million galaxies with r < 28, z < 3). Each
  galaxy has a bulge and a disk with their own sizes, stellar mass, SFR and LSST magnitudes.
- **Made to look like real hosts:** for three groups (SN Ia; hydrogen-rich core collapse; stripped
  envelope and SLSN-I) they find the cosmoDC2 galaxies most like the observed hosts in GHOST
  (Gagliano et al. 2021, about 8,800 supernova hosts with Pan-STARRS photometry), using colours,
  absolute magnitudes and redshift. Each group gets its own host library of about 3 million galaxies.
  Classes without observed hosts (TDE, kilonova, AGN) use random galaxies.
- **Which host each class picks:** a weight map per class, a grid of relative weights in host
  properties:
  - SN Ia: a smooth fit (KDE) to DES SN Ia hosts in stellar mass and SFR, plus a link between the
    supernova's stretch (x1) and its host's mass.
  - SN Iax and 91bg-like: prefer star-forming and passive hosts, using specific SFR (sSFR).
  - SN II, Ib, Ic: a power of stellar mass (0.16 for II, 0.36 for Ib/c), and zero below
    log sSFR = -11.5 (no core-collapse supernovae in dead galaxies).
  - Ic and Ic-BL: also a metallicity term, from a mass-metallicity relation (Mannucci et al. 2010).
  - SLSN-I: suppressed at low sSFR and in massive, highly star-forming galaxies.
  - TDE: piecewise in mass and SFR (French et al. 2020 hosts); AGN: a fit to Stemo et al. 2020.
  - Kilonova: short-GRB hosts as a stand-in.
- **Where in the host:** pick the bulge or the disk (weighted by their light), then a radius from that
  component's profile and a random angle. TDEs and AGN at the centre (inside the radius holding 10–30%
  of the light); kilonovae never in the inner 20%. Beyond 4 DLR the event is hostless (3–8% of most
  classes).
- **Speed:** host libraries and weight maps are made once and stored; for each event SNANA only looks
  at galaxies within a small redshift window and draws from the weighted list.
- **What they say is missing:** no sky positions (hosts sit at RA = Dec = 0), relations fixed with
  redshift, observed samples assumed representative, cosmoDC2 colours poor above z ≈ 0.5, dust not
  linked to the host.

## How elynx does it today (`src/elynx/hosts.py`)

- **Galaxies:** COSMOS2020 (579,676 real galaxies with a photo-z, mass, SFR, size and 11 magnitudes),
  each at its real sky position, which is why real survey stamps of the host are possible.
- **Which host:** galaxies within ±0.02(1 + z) of the transient, weighted by one of three rules set per
  class: stellar mass (6 classes), SFR (29 classes), or the Sullivan et al. 2006 "A+B" mix for SNe Ia
  (5 classes); 1 class uses the default. No sSFR cut, no metallicity, no observed-host fits.
- **Where in the host:** an exponential disk with the ground-based size for every class; never hostless.
- **Transient properties don't depend on the host:** SN Ia stretch, colour and brightness are drawn
  without looking at the host's mass, and host dust (A_V) is drawn the same way for every host.

## What elynx already does better

- Real galaxies with real positions, colours and neighbours (SCOTCH's are simulated and placed at 0, 0).
- Host images, real survey stamps, and photo-z errors from a real photo-z library.

## Proposed changes (all optional, switched on per class or per run)

1. **Host weight functions per class** (`host_model:` in each class file). A small set of named pieces
   that can be multiplied: power of mass, power of SFR, an sSFR cut or soft edge, a metallicity term,
   and a fit (KDE) to an observed host sample. Today's three rules stay as they are and remain the
   default, so existing run files give identical results.
2. **Derived host properties, computed once and cached** next to the host library (a new
   `elynx hosts prepare` step): sSFR, gas-phase metallicity from a mass-metallicity-SFR relation,
   Hubble-based sizes (from the host-image work) and, where available, a bulge/disk split.
3. **Observed host samples** to fit against, each turned once into a weight grid (log mass × log SFR ×
   redshift bins) stored under `data/hosts/weights/`: GHOST (SN Ia, II, stripped envelope), SLSN-I and
   long GRB host surveys (dwarf, metal-poor), TDE hosts (French et al. 2020), FBOTs.
4. **Placement per class** (this is issue #29): bulge or disk, centre for TDEs, outskirts and some hostless
   kilonovae, brightest regions for SLSNe and long GRBs, Hubble sizes, and a hostless fraction.
5. **Transient properties that follow the host:** SN Ia stretch and the "mass step" in brightness,
   host dust that grows with mass and SFR. Off by default; these change the light curves, not just the
   host table.
6. **Validation:** a check, run on any dataset, comparing each class's host mass, SFR, sSFR and offsets
   with the observed samples, with plots for the docs.

## Speed and caching

- The redshift-sorted library already makes the candidate search fast. New weights would be read from
  the cached grids (one lookup per candidate) instead of being computed from formulas each time.
- Grids are small (a few MB per class) and are made once by a script, like the existing photo-z library.
- `elynx hosts prepare` writes the derived columns into a new library file; the original stays, so
  TRAIN_01–03 can still be rebuilt exactly.

## Other ideas to discuss

- Let redshift change the relations (SCOTCH holds them fixed), for example the metallicity threshold.
- Cosmic-web structure comes for free with COSMOS2020 positions; SCOTCH lists it as future work.
- Use these host weights also for the made-up survey work and the TRAIN_04 run file (#28).
