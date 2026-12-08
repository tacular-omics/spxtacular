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

spxtacular is a pure-Python, `NumPy`-based library for processing, analyzing and plotting mass spectra (\autoref{fig:abstract}). A mass spectrometer records each spectrum as a list of peaks defined by mass-to-charge ratio (m/z), intensity and instrument-specific measurements such as ion mobility. spxtacular loads Bruker, Thermo and open-format files directly into a `Spectrum` object and runs each processing stage as a chainable method that returns a new spectrum. Built-in operations cover centroiding, denoising, recalibration, deisotoping, charge-state deconvolution, fragment-ion scoring, spectrum similarity and isobaric reporter-ion quantification. Figures render through either `Plotly` or `Matplotlib` from the same API, and the library reads and writes HUPO Proteomics Standards Initiative (HUPO-PSI) formats and converts spectra to and from other Python mass spectrometry packages.

![The spxtacular workflow on one public spectrum (ProteomeXchange dataset PXD000561, scan 17555, peptide VLHPLEGAVVIIFK). Each panel is headed by the method call that produced it: the spectrum as fetched, after denoising, after deconvolution, after conversion to neutral masses and merging of the ions seen at two charge states, and after scoring against the b and y fragment ions from `peptacular`. The code block is the complete script.](figures/graphical_abstract.png){ #fig:abstract }

# Statement of need

Mass spectrometry search and quantification pipelines process spectra in bulk and output tables of identifications and abundances, hiding the spectrum-level steps, such as centroiding, charge assignment and fragment matching, that decide whether a result holds up. Scientists regularly need to inspect individual spectra to verify ambiguous or high-stakes assignments, diagnose why a pipeline missed or mis-scored a spectrum, or prepare annotated figures for publication. Doing so requires running those same processing steps interactively and seeing how the spectrum changes at each stage. spxtacular takes a spectrum from a vendor file to an annotated figure in one library, and each processing step returns a new spectrum to inspect, plot or pass to another package. It serves scientists checking spectra one at a time and developers who want standalone processing steps in their own tools.

# State of the field

Five Python packages overlap with spxtacular's scope:

* `Pyteomics` [@levitsky2019pyteomics] focuses on file parsers and peptide-level utilities (mass calculation, digestion and FDR filtering) rather than spectrum processing.
* `pyOpenMS` [@rost2014pyopenms] offers a broader data model and collection of mass spectrometry algorithms.
* `ms_deisotope` [@msdeisotope] specializes in averagine-based deisotoping and charge-state deconvolution.
* `matchms` [@huber2020matchms] targets composable spectrum processing and similarity calculations.
* `spectrum_utils` [@bittremieux2023spectrumutils] handles spectrum processing, annotation and plotting.

Covering the full path from vendor file to annotated figure therefore means either building on the C++ `OpenMS` framework through `pyOpenMS` or chaining several smaller packages, converting between spectrum objects and re-attaching peak metadata that the next tool cannot store. Building a separate package rather than contributing to an existing one came down to implementation and data models. `pyOpenMS` and `ms_deisotope` rely on compiled code, and the spectrum models in `matchms` and `spectrum_utils` lack per-peak fields such as charge and ion mobility and do not record whether a spectrum is profile, centroid or deconvoluted. spxtacular is pure Python, extensible without a compiler, and connects to `matchms` and `spectrum_utils` through converters, so users can adopt it for a single stage, such as deconvolution, within an existing pipeline.

# Software design

The core data structure is the `Spectrum` object, which stores m/z values, intensities and optional peak metadata in parallel `NumPy` arrays rather than per-peak objects. Keeping matching entries at the same index enables vectorized operations and interoperability with `NumPy` [@harris2020numpy] and `pandas` [@mckinney2010pandas], at the cost of requiring the library to keep metadata arrays aligned across operations. Processing methods return a new `Spectrum` by default, or modify the input in place when `inplace=True`. A `SpectrumType` value records whether a spectrum is profile, centroid or deconvoluted. One class with a state value keeps method chaining simple across stages, but invalid operations, such as neutral-mass conversion before deconvolution, fail at run time rather than in a type checker, as they would with separate classes per stage. Physical constants, element data and isobaric-tag definitions come from the companion package `tacular` [@tacular].

## Figures

Plotting in spxtacular separates figure layout from rendering, so a single call produces the same figure in either `Plotly` [@plotly2015] or `Matplotlib` [@hunter2007matplotlib]. Sharing one layout layer keeps figures consistent across backends but limits plots to features both libraries support. Supported views cover stick, mirror, fragment-annotated, mass-error, sequence-coverage, faceted, extracted-ion chromatogram and reporter-ion plots, and `compose_figure` arranges them into lettered multi-panel grids (\autoref{fig:abstract}). Three style presets, `paper`, `screen` and `talk`, set fonts, line weights and figure width for journal figures, on-screen viewing and slides. Stick and annotated spectrum plots draw from a plot table, a `pandas` DataFrame with one row per peak that holds its data (m/z, intensity, charge, ion mobility) alongside every visual property, from color and line style to label text, size and angle. Users can edit any row, or build a table from their own data, and redraw with `plot_from_table`.

## Deconvolution

Isotope-cluster detection follows a greedy, apex-first algorithm related to MS-Deconv [@liu2010msdeconv] and THRASH [@horn2000thrash]. Each iteration seeds on the most intense unassigned peak and, for each charge in a user-set range, predicts an isotope envelope from an analyte-specific average composition with a BRAIN-style recurrence [@dittwald2014brain]. Built-in models cover peptides, glycans, lipids, DNA and RNA, and users can define their own. spxtacular aligns the seed to the envelope's apex, matches the remaining isotopes to observed peaks, and scores each charge with the Bhattacharyya coefficient against the full predicted envelope, penalizing missing and excess intensity. Aligning at the apex rather than the first isotope lets the algorithm infer the monoisotopic m/z when that peak is absent. Scoring one seed at a time keeps deconvolution fast and traces every assignment to a single seed and score, but resolves crowded regions locally rather than through a global joint fit.

## Scoring

Fragment-ion scoring reports summary metrics (matched-ion and matched-intensity fractions, the longest run of consecutive fragment ions and mass-error statistics) alongside a binomial probability score and a base-10 hyperscore. The hyperscore follows the dot-product and factorial structure of `X!Tandem` [@craig2004tandem] with unit theoretical intensities, counting neutral-loss and isotope variants of a fragment once. When users supply predicted fragment intensities, spxtacular also reports the normalized spectral contrast angle [@toprak2014spectralangle]. Unit intensities keep the default scores independent of any fragmentation model, but the values are not numerically comparable to scores from a search engine. For spectrum-to-spectrum comparison, spxtacular implements cosine, modified-cosine [@watrous2012networking] and spectral-entropy [@li2021entropy] similarity.

## Reporter-ion quantification

For tandem mass tag (TMT and TMTpro) [@thompson2003tmt] and iTRAQ [@ross2004itraq] experiments, `extract_reporter_ions` takes the most intense peak within a tolerance of each channel's reporter m/z, and `reporter_ion_table` collects intensities across spectra with one row per spectrum. Optional isotope-impurity correction builds an impurity matrix from the reagent lot sheet and solves it by non-negative least squares, preventing negative intensities. The matrix places each impurity by its exact mass shift rather than a nominal ±1 Da step, so ^13^C and ^15^N impurities reach the correct member of each TMT and TMTpro N/C channel pair.

## Readers

spxtacular reads Bruker timsTOF `.d` directories, mzML [@martens2011mzml], Thermo `.raw` files and MGF, MS2 and MSP peak lists through one `Reader` interface, which picks a parser from the file suffix. Every parser returns the same `MsnSpectrum`, a `Spectrum` with acquisition metadata attached. Users can fetch spectra by scan number or native identifier, linking search-engine results back to their spectra. Each format sits behind an optional dependency. The companion packages `mzmlpy` [@mzmlpy] and `tdfpy` [@tdfpy] read mzML and Bruker data, with `tdfpy` decoding `.d` directories in pure Python without Bruker's native library. `fisher-py` [@fisherpy] reads Thermo `.raw` files through Thermo's .NET `RawFileReader`.

## Interoperability

Annotation follows HUPO-PSI formats through two companion packages: `peptacular` [@peptacular] parses a peptide written in ProForma [@leduc2022proforma] and generates its fragment ions, and `paftacular` [@paftacular] writes the label for each matched peak in mzPAF [@klein2024mzpaf]. spxtacular reads and writes spectral libraries in mzSpecLib 1.0 [@klein2024mzpaf]. Public spectra load directly from PRIDE, MassIVE, PeptideAtlas and jPOST by Universal Spectrum Identifier [@deutsch2021usi], and the optional `spectrl` package [@spectrl] encodes any spectrum as a URL-safe token for sharing.

Optional converters move spectra between spxtacular, `matchms` [@huber2020matchms] and `spectrum_utils` [@bittremieux2023spectrumutils]. Conversion to `matchms` stores per-peak charge, isotope score and ion mobility in its metadata, so these fields survive a round trip even after `matchms` filters remove peaks. `spectrum_utils` has a narrower spectrum model, so that conversion warns about any field it drops.

# Research impact statement

[`Spectra`](https://spectra.tacular.dev/), a public interactive spectrum viewer, uses spxtacular for its processing and plotting. `to_spectrl_url` turns a spectrum into a link that the viewer decodes in the browser, so users can share or cite a spectrum without attaching a file. A study of transthyretin amyloidosis measures lysine accessibility by labeling exposed lysines on the folded protein with isotopically distinct tags [@son2023cpp]. Peptides with two lysines yield positional isomers that co-elute and share one fragment spectrum, and spxtacular estimates the proportion of each. Preliminary results were presented at ASMS 2026 [@pankow2026asms].

# AI usage disclosure

During the preparation of this work, the authors used generative AI models from Anthropic (Claude via Claude Code), Google (Gemini via Antigravity) and OpenAI (ChatGPT and Codex), along with their respective web chat interfaces. These tools assisted with code implementation, testing, documentation and manuscript drafting and editing. Human authors made all primary architectural and design decisions, and thoroughly reviewed, modified and validated all AI-generated code and text through manual inspection and automated tests. The authors take full responsibility for the software and the publication.

# Author contributions

Patrick T. Garrett designed and implemented the library and drafted the manuscript. John R. Yates III directed the project and revised the manuscript.

# Conflicts of interest

The authors declare no competing financial interests.

# Acknowledgements

We thank Claire Delahunty, Ph.D., for a careful reading of the manuscript. This work was supported by the U.S. National Institutes of Health (grants R01 HL165168, R01 AG077046, R01 MH100175 and R01 AG075862 to J.R.Y.) and by the Skaggs Graduate School of Chemical and Biological Sciences at The Scripps Research Institute (P.T.G.).

# References
