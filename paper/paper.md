---
title: 'spxtacular: A chainable Python library for mass spectrum processing'
tags:
  - 'Python'
  - 'mass spectrometry'
  - 'deconvolution'
  - 'visualization'
  - 'bioinformatics'
  - 'proteomics'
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

spxtacular is a Python library for processing, analyzing, and plotting mass spectra, with specialized tools for proteomics (\autoref{fig:abstract}). A mass spectrometer records spectra as lists of peaks, each defined by a mass-to-charge ratio (m/z), intensity, and, in some cases, instrument-specific values such as ion mobility. spxtacular reads spectra from instrument files, open formats, and public repositories, removes noise, and determines each ion's charge and mass from its isotope envelope. These general steps work for peptides, glycans, lipids, and nucleic acids. For proteomics, it also matches peaks to the fragments a candidate peptide should produce, scores how well that peptide explains the spectrum, and locates chemical modifications on it. Each processing step returns a spectrum, so users can stop at any point to inspect, plot, or save the result.

![The spxtacular workflow on one public spectrum (peptide VLHPLEGAVVIIFK). Each panel is headed by the method call that produced it: the spectrum as fetched, after denoising, after deconvolution, after conversion to neutral masses and merging of the ions seen at two charge states, and after scoring against the b and y fragment ions from `peptacular`. The code block reproduces the pipeline. USI: `mzspec:PXD000561:Adult_Frontalcortex_bRP_Elite_85_f09:scan:17555`.\label{fig:abstract}](figures/workflow.png)

# Statement of need

Mass spectrometry search and quantification pipelines process spectra in bulk and produce tables of identifications and abundances. These pipelines obscure spectrum-level steps, such as centroiding, charge assignment, and fragment matching. Researchers need to inspect individual spectra to verify ambiguous or important identifications, diagnose missed or mis-scored spectra, or prepare annotated figures for publication. Each task requires running processing steps on a single spectrum and examining each step's output. In Python, that currently takes either the C++ `OpenMS` framework through `pyOpenMS` or a chain of smaller packages to read the file, deconvolute, score, and plot. Each package in the chain has its own spectrum object, so users write conversion code and can lose per-peak values such as charge and ion mobility along the way. spxtacular runs every step, from reading a vendor file to drawing an annotated figure, on one spectrum object that keeps per-peak values attached. It targets researchers analyzing individual spectra and developers building Python-based mass spectrometry tools or browser-based viewers.

# State of the field

Five Python packages overlap with spxtacular's scope (\autoref{tab:compare}). `Pyteomics` [@levitsky2019pyteomics] provides file parsers and peptide-level utilities. `pyOpenMS` [@rost2014pyopenms] binds the C++ `OpenMS` library and offers the broadest collection of algorithms. `ms_deisotope` [@msdeisotope] specializes in averagine-based [@senko1995averagine] deisotoping and charge-state deconvolution. `matchms` [@huber2020matchms] targets composable processing and spectral similarity, and `spectrum_utils` [@bittremieux2023spectrumutils] handles filtering, fragment annotation, and plotting.

| Package | Vendor files | Deconvolution | Peptide scoring | Annotated plots | Per-peak metadata | Pyodide |
|----------------|:---------:|:-------------:|:---------:|:----------:|:-----------:|:--------:|
| Pyteomics | No | No | No | Yes | No | Yes |
| pyOpenMS | Yes | Yes | Yes | Yes | Yes | No |
| ms_deisotope | Yes | Yes | No | Partial | Yes | No |
| matchms | No | No | No | Partial | No | No |
| spectrum_utils | No | No | No | Yes | No | No |
| spxtacular | Yes | Yes | Yes | Yes | Yes | Yes |

Table: Feature coverage of Python mass spectrometry packages at the time of writing. Per-peak metadata, charge and ion mobility stored per peak in the package's spectrum model. Partial, plotting without computed fragment-ion labels. \label{tab:compare}

`pyOpenMS` comes closest, but it is a large compiled framework that users extend in C++. Adding per-peak charge and ion mobility to `matchms` or `spectrum_utils` would change their core spectrum models, and both require `numba`, which `Pyodide`, a Python runtime for web browsers, does not provide. We therefore built a focused package that users extend in Python. It carries these fields from deconvolution through neutral-mass conversion and annotation, and its core installs under `Pyodide`.

# Software design

The core `Spectrum` class stores m/z, intensity, and optional peak metadata in parallel `NumPy` arrays, rather than as per-peak objects. This structure enables vectorized operations and direct interoperability with `NumPy` [@harris2020numpy] and `pandas` [@mckinney2010pandas], but it requires keeping all arrays aligned. By default, processing methods return a new `Spectrum`, so each step's output remains available for inspection at the cost of a copy of every peak array, though `inplace=True` modifies the input instead. A `SpectrumType` attribute marks each spectrum as profile, centroid, or deconvoluted. Keeping one class simplifies method chaining, but invalid operations fail at runtime rather than in a type checker.

The companion package `tacular` [@tacular] provides physical constants and element data, keeping the core library focused on spectrum processing. spxtacular requires only `NumPy`, `pandas`, `Plotly`, `tacular`, `peptacular`, and `paftacular`, and has no compiled extensions of its own. The tradeoff is slower deconvolution, which the optional `numba` extra speeds up through just-in-time compilation. Other optional extras include the mzML, Bruker, and Thermo readers, the `Matplotlib` backend, and the `matchms`, `spectrum_utils`, and `spectrl` converters.

## Figures

spxtacular separates figure layout from rendering, so a single call renders the same layout in either `Plotly` [@plotly2015] or `Matplotlib` [@hunter2007matplotlib]. A shared layout layer provides consistency across backends, but it limits plots to features both libraries support. Supported visualization types include stick, mirror, fragment-annotated, mass-error, sequence-coverage, faceted, extracted-ion chromatogram, and reporter-ion plots. spxtacular can also combine these into lettered multi-panel grids. Style presets adjust fonts, line weights, and figure widths for journal, web, and slide output. For finer control, stick and annotated plots draw from a `pandas` DataFrame with one row per peak, holding peak values and visual properties. Users can edit any row and redraw the figure, or supply their own DataFrame.

## Deconvolution

Isotope-cluster detection in spxtacular uses THRASH's greedy, seed-by-seed selection approach [@horn2000thrash], rather than MS-Deconv's graph-based global selection [@liu2010msdeconv]. In each iteration, the algorithm selects the most intense unassigned peak as a seed and, for each charge within a user-defined range, predicts an isotope envelope based on an analyte-specific average composition using a BRAIN-style recurrence [@dittwald2014brain]. Built-in models are available for peptides, glycans, lipids, DNA, and RNA, and users may define custom models. spxtacular aligns the seed to the envelope's apex, matches remaining isotopes to observed peaks, and scores each charge using the Bhattacharyya coefficient against the full predicted envelope, penalizing both missing and excess intensity. Aligning at the apex, rather than the first isotope, lets the algorithm infer the monoisotopic m/z when that peak is absent. Scoring one seed at a time traces each assignment to a specific seed and score, but it resolves crowded regions locally rather than through a global joint fit.

## Scoring

spxtacular evaluates a peptide against a spectrum by matching its theoretical fragment ions to observed peaks. It then reports four descriptive measures: the fraction of ions found, the proportion of spectrum intensity they explain, the longest consecutive run within a single ion series, and the mean absolute mass error. Two scores rate the overall match. The binomial score is the −log~10~ probability that at least as many observed peaks as were matched would fall within the fragment tolerance windows by chance. The hyperscore is the log~10~ of the summed matched intensity times the factorial of the matched-ion count in each series, following `X!Tandem` [@craig2004tandem] but weighting every theoretical ion equally, removing the need for a fragmentation model. When predicted fragment intensities are available, spxtacular also reports the normalized spectral contrast angle [@toprak2014spectralangle]. For spectrum-to-spectrum comparison, spxtacular implements cosine, modified cosine [@watrous2012networking], and spectral entropy [@li2021entropy] similarity. For modification site localization, it scores each candidate placement with the Ascore method [@beausoleil2006ascore], using fragment tolerance to estimate the random-match probability.

## Reporter-ion quantification

Isobaric labels such as TMT [@thompson2003tmt], TMTpro [@li2020tmtpro], and iTRAQ [@ross2004itraq] multiplex several samples in one run through cleavable, mass-separated reporter ions. spxtacular extracts these reporter-ion intensities across spectra and corrects them for reagent-isotope impurities using non-negative least squares. It assigns each impurity by its exact mass shift rather than a nominal 1 Da step, keeping ^13^C and ^15^N impurities in the correct channel for each TMT and TMTpro N/C pair [@mcalister2012tmt].

## Readers

A single reader interface opens Bruker timsTOF `.d` directories, mzML [@martens2011mzml] files, Thermo `.raw` files, and MGF, MS2 [@mcdonald2004ms2], or MSP peak lists. It automatically selects the parser based on the file suffix. Every parser returns a `Spectrum` with acquisition metadata attached. Users can fetch spectra by scan number or native identifier, so search-engine results link directly back to their spectra. spxtacular parses MGF, MS2, and MSP itself. Optional companion packages handle mzML and Bruker data: `mzmlpy` [@mzmlpy] reads mzML files and `tdfpy` [@tdfpy] decodes `.d` directories without Bruker's native library. For Thermo `.raw` files, `fisher-py` [@fisherpy] wraps Thermo's .NET `RawFileReader`.

## Interoperability

Community standards and direct converters connect spxtacular to the wider mass spectrometry ecosystem. To annotate peptide spectra, `peptacular` [@peptacular] reads peptides written in ProForma [@leduc2022proforma] and generates their fragment ions, and `paftacular` [@paftacular] labels each matched peak in mzPAF [@klein2024mzpaf]. Spectral libraries in mzSpecLib 1.0 [@klein2024mzpaf] use the same labels, so spxtacular can save annotated spectra to a library and load them back. Beyond local files, public spectra load directly from PRIDE, MassIVE, PeptideAtlas, and jPOST by Universal Spectrum Identifier [@deutsch2021usi], and the optional `spectrl` package [@spectrl] encodes and decodes spectra as a URL-safe token for sharing.

Converters move spectra between spxtacular, `matchms` [@huber2020matchms], and `spectrum_utils` [@bittremieux2023spectrumutils]. Conversion to `matchms` stores per-peak charge, isotope score, and ion mobility in its metadata, so these fields survive a round trip even after `matchms` filters remove peaks. `spectrum_utils` has a narrower spectrum model, so that conversion warns about any field it drops. Users can therefore adopt spxtacular for any of its stages, such as deconvolution or scoring, within an existing `matchms` or `spectrum_utils` pipeline.

# Research impact statement

An ongoing study of transthyretin amyloidosis uses spxtacular to analyze lysine accessibility, which the study measures by labeling exposed lysines on the folded protein with isotopically distinct tags [@son2023cpp]. When a peptide's two lysines carry different tags, the tags can appear in either order, yielding two peptidoforms that co-elute and share one fragment spectrum; spxtacular estimates the proportion of each. Preliminary results were presented at ASMS 2026 [@pankow2026asms]. spxtacular also powers the processing and plotting in the public [Spectra web viewer](https://spectra.tacular.dev/). It turns a spectrum into a link the viewer decodes in the browser, so users can share or cite a spectrum without attaching a file. No other manuscript describes spxtacular.

# AI usage disclosure

The authors used Claude Sonnet 5.5 and Claude Opus 5.5 (Claude Code), GPT-6.2 Astra (ChatGPT and Codex), and Gemini 4 Neon (Antigravity) for code implementation, refactoring, test scaffolding, documentation, and manuscript drafting and editing. The authors made all architectural and design decisions and reviewed, modified, and validated all AI-generated code and text through manual inspection and the automated test suite.

# Acknowledgements

We thank Claire Delahunty for reading the manuscript. NIH grants R01 HL165168, R01 AG077046, R01 MH100175, and R01 AG075862 (J.R.Y.) and the Skaggs Graduate School of Chemical and Biological Sciences at Scripps Research (P.T.G.) supported this work. The funders had no role in designing, implementing, or describing the software.

# References
