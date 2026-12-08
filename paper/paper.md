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

spxtacular is a pure-Python, `NumPy`-based library for processing, analyzing and plotting mass spectra (\autoref{fig:abstract}). A mass spectrometer records each spectrum as a list of peaks defined by mass-to-charge ratio (m/z), intensity and instrument-specific measurements such as ion mobility. Turning a raw spectrum into identified or quantified molecules takes several steps: removing noise, working out which peaks come from the same molecule, and comparing the result with predicted fragments or reference spectra. spxtacular runs each step as a method on a single spectrum object, so an analysis reads as a short chain of calls and every intermediate result can be inspected or plotted. It reads vendor and open file formats, produces publication-quality figures, and exchanges data through community standards and converters for other Python packages. Its isotope models cover peptides, glycans, lipids and nucleic acids, so it applies across proteomics, metabolomics and related fields.


![The spxtacular workflow on one public spectrum (ProteomeXchange dataset PXD000561, scan 17555, peptide VLHPLEGAVVIIFK). Each panel is headed by the method call that produced it: the spectrum as fetched, after denoising, after deconvolution, after conversion to neutral masses and merging of the ions seen at two charge states, and after scoring against the b and y fragment ions from `peptacular`. The code block reproduces the pipeline.\label{fig:abstract}](figures/graphical_abstract.png)

# Statement of need

Mass spectrometry search and quantification pipelines process spectra in bulk and output tables of identifications and abundances. They hide the spectrum-level steps that decide whether a result holds up, such as centroiding, charge assignment and fragment matching. Mass spectrometry researchers regularly need to inspect individual spectra to verify ambiguous or key identifications, diagnose why a pipeline missed or mis-scored a spectrum, or prepare annotated figures for publication. Each of these tasks requires running those processing steps on a single spectrum and inspecting the output. Existing Python libraries cover parts of this workflow, but none handle the full path in pure Python without losing per-peak metadata. spxtacular takes a spectrum from a vendor file to an annotated figure in one library. Each processing step returns a new spectrum ready to inspect, plot or export. It is designed for mass spectrometry researchers examining individual spectra and developers building custom analysis pipelines.

# State of the field

Five Python packages overlap with spxtacular's scope:

* `Pyteomics` [@levitsky2019pyteomics] focuses on file parsers and peptide-level utilities (mass calculation, digestion and FDR filtering) rather than spectrum processing.
* `pyOpenMS` [@rost2014pyopenms] offers a broader data model and collection of mass spectrometry algorithms.
* `ms_deisotope` [@msdeisotope] specializes in averagine-based deisotoping and charge-state deconvolution.
* `matchms` [@huber2020matchms] targets composable spectrum processing and similarity calculations.
* `spectrum_utils` [@bittremieux2023spectrumutils] handles spectrum processing, annotation and plotting.

Covering the full path from vendor file to annotated figure therefore means either building on the C++ `OpenMS` framework through `pyOpenMS` or chaining several smaller packages. Chaining packages means converting between spectrum objects and re-attaching peak metadata that the next tool cannot store. Building a separate package rather than contributing to an existing one came down to implementation and data models. `pyOpenMS` and `ms_deisotope` rely on compiled code. The spectrum models in `matchms` and `spectrum_utils` do not track processing state or per-peak fields such as charge and ion mobility, which spxtacular carries from deconvolution through neutral-mass conversion and annotation. spxtacular fills this gap by handling the entire workflow in pure Python (apart from the optional Thermo reader) while keeping processing state and per-peak metadata attached at every stage.

# Software design

The core `Spectrum` class stores m/z, intensity and optional peak metadata in parallel `NumPy` arrays rather than per-peak objects. This layout enables vectorized operations and interoperability with `NumPy` [@harris2020numpy] and `pandas` [@mckinney2010pandas]. The tradeoff is that the library must keep all arrays aligned whenever peaks are filtered or modified. Processing methods return a new `Spectrum` by default, or modify the input in place when `inplace=True`. A `SpectrumType` value records whether a spectrum is profile, centroid or deconvoluted. One class with a state value keeps method chaining simple across stages, but invalid operations fail at run time rather than in a type checker, as they would with separate classes per stage. To keep the core library focused on spectrum processing, physical constants, element data and isobaric-tag definitions are delegated to the companion package `tacular` [@tacular].

## Figures

Plotting in spxtacular separates figure layout from rendering, so a single call can render the same layout in either `Plotly` [@plotly2015] or `Matplotlib` [@hunter2007matplotlib]. Sharing one layout layer keeps figures consistent across backends but limits plots to features both libraries support. Supported views cover stick, mirror, fragment-annotated, mass-error, sequence-coverage, faceted, extracted-ion chromatogram and reporter-ion plots, and `compose_figure` arranges them into lettered multi-panel grids. The `paper`, `screen` and `talk` presets adjust fonts, line weights and figure widths for journals, screens and slides. For finer control, stick and annotated plots are built from a `pandas` DataFrame with one row per peak. Each row holds peak values like m/z and intensity alongside visual properties like color and label text. Users can edit any row and redraw the figure with `plot_from_table` or pass in their own DataFrame.

## Deconvolution

Isotope-cluster detection follows a greedy, apex-first algorithm related to MS-Deconv [@liu2010msdeconv] and THRASH [@horn2000thrash]. Each iteration seeds on the most intense unassigned peak and, for each charge in a user-set range, predicts an isotope envelope from an analyte-specific average composition with a BRAIN-style recurrence [@dittwald2014brain]. Built-in models cover peptides, glycans, lipids, DNA and RNA, and users can define their own. spxtacular aligns the seed to the envelope's apex, matches the remaining isotopes to observed peaks, and scores each charge with the Bhattacharyya coefficient against the full predicted envelope, penalizing missing and excess intensity. Aligning at the apex rather than the first isotope lets the algorithm infer the monoisotopic m/z when that peak is absent. Scoring one seed at a time keeps deconvolution fast and traces every assignment to a single seed and score, but resolves crowded regions locally rather than through a global joint fit.

## Scoring

spxtacular scores a peptide against a spectrum by matching its theoretical fragment ions to observed peaks. From those matches it reports the fraction of ions matched, the fraction of spectrum intensity they explain, the longest consecutive run within one ion series and the mean absolute mass error. It also computes a binomial probability score, a base-10 hyperscore and, given predicted fragment intensities, the normalized spectral contrast angle [@toprak2014spectralangle]. The hyperscore follows `X!Tandem` [@craig2004tandem] but weights every theoretical ion equally. This removes the need for a fragmentation model, though the values differ from search-engine hyperscores. For spectrum-to-spectrum comparison, spxtacular implements cosine, modified-cosine [@watrous2012networking] and spectral-entropy [@li2021entropy] similarity.

## Reporter-ion quantification

Isobaric labels such as tandem mass tags (TMT and TMTpro) [@thompson2003tmt] and iTRAQ [@ross2004itraq] let several samples run together. Each sample produces its own reporter ion in the fragment spectrum. `extract_reporter_ions` takes the most intense peak near each channel's reporter m/z, and `reporter_ion_table` collects these intensities into one row per spectrum. Optional impurity correction takes the impurity percentages from the reagent lot sheet and solves for corrected intensities by non-negative least squares, so no intensity goes negative. It assigns each impurity by its exact mass shift rather than a nominal 1 Da step, which keeps ^13^C and ^15^N impurities in the correct channel of each TMT and TMTpro N/C pair.

## Readers

One `Reader` interface opens Bruker timsTOF `.d` directories, mzML [@martens2011mzml] files, Thermo `.raw` files and MGF, MS2 or MSP peak lists. It selects the parser automatically from the file suffix. Every parser returns an `MsnSpectrum`, which is a `Spectrum` with acquisition metadata attached. Users can fetch spectra by scan number or native identifier, so search-engine results link directly back to their spectra. Parsers for MGF, MS2 and MSP are built in. Optional companion packages handle mzML and Bruker data: `mzmlpy` [@mzmlpy] reads mzML files and `tdfpy` [@tdfpy] decodes `.d` directories in pure Python. For Thermo `.raw` files, `fisher-py` [@fisherpy] wraps Thermo's .NET `RawFileReader`.

## Interoperability

Community standards and direct converters connect spxtacular to the wider mass spectrometry ecosystem. For peptide annotation, `peptacular` [@peptacular] parses a peptide written in ProForma [@leduc2022proforma] and generates its fragment ions, and `paftacular` [@paftacular] writes each matched peak's label in mzPAF [@klein2024mzpaf]. These labels carry over into spectral libraries, which spxtacular reads and writes in mzSpecLib 1.0 [@klein2024mzpaf]. Beyond local files, public spectra load directly from PRIDE, MassIVE, PeptideAtlas and jPOST by Universal Spectrum Identifier [@deutsch2021usi], and the optional `spectrl` package [@spectrl] encodes any spectrum as a URL-safe token for sharing.

Optional converters move spectra between spxtacular, `matchms` [@huber2020matchms] and `spectrum_utils` [@bittremieux2023spectrumutils]. Conversion to `matchms` stores per-peak charge, isotope score and ion mobility in its metadata, so these fields survive a round trip even after `matchms` filters remove peaks. `spectrum_utils` has a narrower spectrum model, so that conversion warns about any field it drops. Users can therefore adopt spxtacular for a single stage, such as deconvolution, within an existing `matchms` or `spectrum_utils` pipeline.

# Research impact statement

spxtacular already supports ongoing research and a public tool. A study of transthyretin amyloidosis measures lysine accessibility by labeling exposed lysines on the folded protein with isotopically distinct tags [@son2023cpp]. Peptides with two lysines yield positional isomers that co-elute and share one fragment spectrum, and spxtacular estimates the proportion of each. Preliminary results were presented at ASMS 2026 [@pankow2026asms]. spxtacular also powers the processing and plotting in [`Spectra`](https://spectra.tacular.dev/), a public interactive spectrum viewer. spxtacular's `to_spectrl_url` method turns a spectrum into a link that the viewer decodes in the browser, so users can share or cite a spectrum without attaching a file. spxtacular has not been described in any other publication, published or in preparation.

# AI usage disclosure

The authors used Anthropic Claude Sonnet 5.5 and Claude Opus 5.5 through Claude Code, OpenAI GPT-6.2 Astra through ChatGPT and Codex, and Google Gemini 4 Neon through Antigravity. These tools assisted with code implementation, refactoring, test scaffolding, documentation, and manuscript drafting and editing. The human authors made all architectural and design decisions, and reviewed, modified and validated all AI-generated code and text through manual inspection and the automated test suite. The authors take full responsibility for the software and the publication.

# Author contributions

Patrick T. Garrett designed and implemented the library and drafted the manuscript. John R. Yates III directed the project and revised the manuscript.

# Conflicts of interest

The authors declare no competing financial interests.

# Acknowledgements

We thank Claire Delahunty, Ph.D., for a careful reading of the manuscript. This work was supported by the U.S. National Institutes of Health (grants R01 HL165168, R01 AG077046, R01 MH100175 and R01 AG075862 to J.R.Y.) and by the Skaggs Graduate School of Chemical and Biological Sciences at The Scripps Research Institute (P.T.G.). The funders had no role in the design, implementation or description of the software.

# References
