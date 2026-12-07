---
title: 'spxtacular: A chainable Python library for mass spectrum processing'
tags:
  - 'Python'
  - 'mass spectrometry'
  - 'deconvolution'
  - 'visualization'
  - 'bioinformatics'
  - 'proteomics'
  - 'metabolomics'
authors:
  - name:
      given-names: 'Patrick T.'
      surname: 'Garrett'
    orcid: 0000-0002-8434-9693
    email: pgarrett@scripps.edu
    affiliation: 1
  - name:
      given-names: 'John R.'
      surname: 'Yates'
      suffix: 'III'
    orcid: 0000-0001-5267-1672
    email: jyates@scripps.edu
    corresponding: true
    affiliation: 1
affiliations:
  - name: 'The Scripps Research Institute, La Jolla, CA 92037, USA'
    index: 1
date: '2 December 2026'
bibliography: paper.bib
---

# Summary

spxtacular is a pure-Python, `NumPy`-based library for processing, analyzing and plotting mass spectra (\autoref{fig:abstract}). A mass spectrometer records each spectrum as a list of peaks defined by mass-to-charge ratio (m/z), intensity and instrument-specific measurements such as ion mobility. spxtacular loads Bruker, Thermo and open-format files directly into a `Spectrum` object and runs each processing stage as a chainable method that returns a new spectrum. Built-in operations cover centroiding, denoising, recalibration, deisotoping, charge-state deconvolution, fragment-ion scoring, spectrum similarity and isobaric reporter-ion quantification. Figures render through either `Plotly` or `Matplotlib` from the same API, and the library reads and writes HUPO-PSI formats and converts spectra to and from matchms and spectrum_utils.

![The spxtacular workflow on one public spectrum (ProteomeXchange dataset PXD000561, scan 17555, peptide VLHPLEGAVVIIFK). Each panel is headed by the method call that produced it: the spectrum as fetched, after denoising, after deconvolution, after conversion to neutral masses and merging of the ions seen at two charge states, and after scoring against the b and y fragment ions from `peptacular`. The code block is the complete script.](figures/graphical_abstract.png){ #fig:abstract }

# Statement of need

Mass spectrometry search and quantification pipelines process spectra in bulk and output tables of identifications and abundances, hiding the spectrum-level steps, such as centroiding, charge assignment and fragment matching, that decide whether an identification holds up. Scientists checking a result need to run those steps on one spectrum and see how it changes at each stage. spxtacular takes a spectrum from a vendor file to an annotated figure in one library, and each processing step returns a new spectrum to inspect, plot or pass to another package. It serves scientists examining individual spectra and developers who want standalone processing steps in their own tools.

# State of the field

Five Python packages overlap with spxtacular's scope. `Pyteomics` [@levitsky2019pyteomics] emphasizes file access and proteomics utilities, while `pyOpenMS` [@rost2014pyopenms] provides a broader data model and collection of mass spectrometry algorithms. `ms_deisotope` [@msdeisotope] supports averagine-based deisotoping and charge-state deconvolution, `matchms` [@huber2020matchms] supports composable spectrum processing and similarity calculations, and `spectrum_utils` [@bittremieux2023spectrumutils] supports spectrum processing, annotation and plotting. Covering the full path from vendor file to annotated figure therefore means either wrapping the C++ OpenMS library or chaining several packages, converting between their spectrum objects and re-attaching peak metadata, such as charge and ion mobility, that the next package cannot store.

Building a separate package rather than contributing to an existing one came down to implementation and data models. Both `pyOpenMS` and `ms_deisotope` rely on compiled code. Extending `pyOpenMS`, for instance, means writing C++, Python bindings and platform-specific builds. spxtacular instead builds on `NumPy` arrays and ships as one pure-Python wheel that users can extend in Python. Only its optional Thermo reader needs a native runtime.

Existing pure-Python packages like `matchms` use a different data model: a matchms spectrum holds peaks and a metadata dictionary, with no record of whether it is profile, centroid or deconvoluted, and processing reports cover a pipeline run rather than individual spectra. spxtacular stores that state directly on each spectrum, including deconvolution and calibration settings. Rather than building inside those codebases, spxtacular connects to `matchms` and `spectrum_utils` through converters.

# Software design

The core data structure is the `Spectrum` object, which stores m/z values, intensities and optional peak metadata in parallel `NumPy` arrays rather than per-peak objects. Keeping matching entries at the same index enables vectorized operations and interoperability with `NumPy` [@harris2020numpy] and `pandas` [@mckinney2010pandas], at the cost of requiring the library to keep metadata arrays aligned across operations. Processing methods return a new `Spectrum` by default and leave the input unchanged, or modify the spectrum in place when `inplace=True`. A `SpectrumType` value records whether a spectrum is profile, centroid or deconvoluted. One class with a state value keeps method chaining simple across stages, but invalid operations, such as neutral-mass conversion before deconvolution, fail at run time rather than in a type checker, as they would with separate classes per stage. Physical constants, element data and isobaric-tag definitions come from the companion package `tacular` [@tacular].

## Figures

Plotting in spxtacular separates figure layout from rendering, so a single call produces the same figure in either Plotly [@plotly2015] or Matplotlib [@hunter2007matplotlib]. Both backends export to PDF, SVG and PNG. Supported views cover stick, mirror, fragment-annotated, mass-error, sequence-coverage, faceted, extracted-ion chromatogram and reporter-ion plots. For multi-panel layouts, `compose_figure` arranges individual plots into lettered grids (\autoref{fig:abstract}). Style presets for papers, screens and talks configure fonts, line weights and figure widths in millimeters. Ion series use palettes checked against color-vision deficiency, and optional dash patterns keep series distinguishable without color.

Stick and annotated spectra draw from a plot table, a `pandas` DataFrame with one row per peak that pairs plotted values with visual properties: color, line width, opacity, dash style, label text, size, color and angle, and hover text. Users can edit any row and redraw with `plot_from_table`, or build a DataFrame from their own data and pass it to the same renderer. For accessibility, `table_view` converts this DataFrame into an HTML table, giving screen-reader users access to values omitted by labels and tooltips.

## Deconvolution

Isotope-cluster detection follows a greedy, apex-first algorithm related to MS-Deconv [@liu2010msdeconv] and THRASH [@horn2000thrash]. Each iteration takes the most intense unassigned peak as a seed and tests each charge state in a user-set range. For each charge, a BRAIN-style recurrence [@dittwald2014brain] predicts an isotope distribution from an analyte-specific average elemental composition. Built-in models cover peptides, glycans, lipids, DNA and RNA, and users can define custom compositions. spxtacular aligns the seed to the apex of the predicted envelope and matches the remaining predicted isotopes to observed peaks within mass-error, relative-abundance and optional ion-mobility tolerances. At high masses, where neighboring isotopes have nearly equal predicted abundance, it repeats this alignment for each near-apex isotope, because the observed maximum may not fall on the predicted apex.

The Bhattacharyya coefficient between the matched peaks and the full predicted isotope envelope scores each candidate charge state. Missing peaks and excess observed intensity lower the score, and any unmatched predicted isotope above a user-set detection threshold adds a further penalty. The highest-scoring charge and alignment claim the cluster if they match at least two peaks and clear a minimum score. Otherwise, the seed remains a singleton. Because alignment starts at the apex rather than the first isotope, the algorithm can still infer the monoisotopic m/z when that peak is absent. Scoring one seed at a time keeps deconvolution fast and traces every assignment to a single seed and score, but the algorithm resolves crowded regions locally rather than through a global joint fit.

## Scoring

Fragment-ion scoring reports summary metrics (matched-ion fraction and mass-error statistics) alongside the normalized spectral contrast angle [@toprak2014spectralangle] and a base-10 hyperscore. The hyperscore follows the dot-product and factorial structure of `X!Tandem` [@craig2004tandem], using unit theoretical intensities and counting each matched peak once in the intensity term and each fragment once per ion series, so neutral-loss and isotope variants of one fragment do not inflate the factorial. For spectrum-to-spectrum comparison, spxtacular implements cosine, modified-cosine [@watrous2012networking] and spectral-entropy [@li2021entropy] similarity.

## Reporter-ion quantification

For tandem mass tag (TMT and TMTpro) [@thompson2003tmt] and iTRAQ [@ross2004itraq] experiments, `extract_reporter_ions` takes the most intense peak within a tolerance of each channel's reporter m/z, and `reporter_ion_table` collects intensities across spectra with one row per spectrum. Optional isotope-impurity correction builds an impurity matrix from the reagent lot sheet and solves the system by non-negative least squares, preventing negative intensities.

## Readers

spxtacular reads Bruker timsTOF `.d` directories, mzML [@martens2011mzml], Thermo `.raw` files and MGF, MS2 and MSP peak lists through one `Reader` interface, which picks a parser from the file suffix. Every parser returns the same `MsnSpectrum`, a `Spectrum` with acquisition metadata attached. Users can fetch spectra by scan number or native identifier, which links search-engine results directly back to their spectra. Each format sits behind an optional dependency. The companion packages `mzmlpy` [@mzmlpy] and `tdfpy` [@tdfpy] read mzML and Bruker data, with `tdfpy` decoding `.d` directories in pure Python without Bruker's native library. `fisher-py` [@fisherpy] reads Thermo `.raw` files by wrapping Thermo's `RawFileReader` .NET assemblies, so it needs a .NET runtime.

## Interoperability

Annotation follows HUPO Proteomics Standards Initiative formats through two companion packages: `peptacular` [@peptacular] parses a peptide written in ProForma [@leduc2022proforma] and generates its fragment ions, and `paftacular` [@paftacular] writes the label for each matched peak in mzPAF [@klein2024mzpaf]. Spectral libraries use mzSpecLib 1.0 [@klein2024mzpaf] for both reading and writing. Public spectra load directly from PRIDE, MassIVE, PeptideAtlas and jPOST by Universal Spectrum Identifier [@deutsch2021usi], and the optional `spectrl` package [@spectrl] encodes any spectrum as a URL-safe token for sharing.

Optional converters move spectra between spxtacular, `matchms` [@huber2020matchms] and `spectrum_utils` [@bittremieux2023spectrumutils]. Conversion to `matchms` stores per-peak charge, isotope score and ion mobility in its metadata, so these fields survive a round trip even after matchms filters remove peaks. `spectrum_utils` has a narrower spectrum model, so that conversion warns about any field it drops.

# Research impact statement

[`Spectra`](https://spectra.tacular.dev/), a public interactive spectrum viewer, uses spxtacular for its processing and plotting. Using the URL-safe tokens from `spectrl`, `to_spectrl_url` turns a spectrum into a link that the viewer decodes in the browser, so it can be shared with a colleague or cited in a manuscript without attaching a file or sending data to a server. A study of transthyretin amyloidosis uses spxtacular to analyze lysine accessibility, which it measures by labeling exposed lysines on the folded protein with isotopically distinct tags [@son2023cpp]. Peptides with two lysines yield positional isomers that co-elute and share one fragment spectrum, and spxtacular estimates the proportion of each. Preliminary results were presented at ASMS 2026 [@pankow2026asms].

# AI usage disclosure

During the preparation of this work, the authors used generative AI models from Anthropic (Claude via Claude Code), Google (Gemini via Antigravity) and OpenAI (ChatGPT and Codex), along with their respective web chat interfaces. These tools assisted with code implementation, testing, documentation and manuscript drafting and editing. Human authors made all primary architectural and design decisions, and thoroughly reviewed, modified and validated all AI-generated code and text through manual inspection and automated tests. The authors take full responsibility for the software and the publication.

# Author contributions

Patrick T. Garrett designed and implemented the library and drafted the manuscript. John R. Yates III directed the project and revised the manuscript.

# Conflicts of interest

The authors declare no competing financial interests.

# Acknowledgements

We thank Claire Delahunty, Ph.D., for a careful reading of the manuscript. This work was supported by the U.S. National Institutes of Health (grants R01 HL165168, R01 AG077046, R01 MH100175 and R01 AG075862 to J.R.Y.) and by the Skaggs Graduate School of Chemical and Biological Sciences at The Scripps Research Institute (P.T.G.).

# References
