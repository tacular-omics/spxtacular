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

spxtacular is a pure-Python, `NumPy`-based library for processing, analyzing and plotting mass spectra (\autoref{fig:abstract}). A mass spectrometer records each spectrum as a list of peaks defined by mass-to-charge ratio (m/z), intensity and instrument-dependent measurements such as ion mobility. spxtacular loads Bruker, Thermo and open-format files directly into a `Spectrum` object and runs each processing stage as a chainable method that returns a new spectrum. Built-in operations cover centroiding, denoising, isotopic deconvolution, fragment-ion matching and scoring, spectrum similarity and isobaric reporter-ion quantification, so researchers can inspect intermediate results after any step. Figures render through either `Plotly` or `Matplotlib` from the same API, and the library connects directly to community data standards and other Python mass spectrometry packages.


![The spxtacular workflow on one public spectrum (ProteomeXchange dataset PXD000561, scan 17555, peptide VLHPLEGAVVIIFK). Each panel is headed by the method call that produced it: the spectrum as fetched, after denoising, after deconvolution, after conversion to neutral masses and merging of the ions seen at two charge states, and after scoring against the b and y fragment ions from `peptacular`. The code block is the complete script.](figures/graphical_abstract.png){ #fig:abstract }

# Statement of need

Mass spectrometry search and quantification pipelines process spectra in bulk and output tables of identifications and abundances, hiding the spectrum-level steps that decide whether a result holds up. Scientists who want to inspect an individual spectrum need tools to run those same steps by hand and see how the spectrum changes at each stage. Python already has strong tools for parts of this workflow. Carrying a single spectrum from a vendor file through every intermediate processing step to an annotated figure still requires either Python wrappers around a large C++ library or several smaller packages. Combining separate packages forces users to convert between spectrum objects and track per-peak metadata manually when the next tool cannot store it. spxtacular covers this whole path in one library. Each step returns a new spectrum, ready to inspect, plot or export to another package. It is built for scientists examining individual spectra and developers who want standalone processing steps in their own tools.

# State of the field

Five Python packages overlap with spxtacular's scope. `Pyteomics` [@levitsky2019pyteomics] emphasizes file access and proteomics utilities, while `pyOpenMS` [@rost2014pyopenms] provides a broader data model and collection of mass spectrometry algorithms. `ms_deisotope` [@msdeisotope] supports averagine-based deisotoping and charge-state deconvolution, `matchms` [@huber2020matchms] supports composable spectrum processing and similarity calculations, and `spectrum_utils` [@bittremieux2023spectrumutils] supports spectrum processing, annotation and plotting. spxtacular differs by covering the path from vendor file to annotated figure in one `NumPy`-based library whose processing methods chain.

Building a separate package rather than contributing to an existing one came down to implementation and data models. Both `pyOpenMS` and `ms_deisotope` rely on compiled code. Extending `pyOpenMS`, for instance, means writing C++, Python bindings and platform-specific builds. spxtacular is instead built on `NumPy` arrays and distributed as one pure-Python wheel that can be extended in Python. Only its optional Thermo reader needs a native runtime. Existing pure-Python packages like `matchms` have a different data model and do not track whether a spectrum is profile, centroid or deconvoluted, or record which processing steps were applied. spxtacular stores that state directly on the spectrum, including deconvolution and calibration settings. Rather than building inside those codebases, spxtacular connects to `matchms` and `spectrum_utils` through converters so users can adopt it for one stage without replacing an existing pipeline.

# Software design

The core data structure is the `Spectrum` object. Rather than storing one object per peak, it holds m/z values, intensities and optional peak-level metadata in parallel `NumPy` arrays so entries at the same index describe the same peak. This keeps operations vectorized and interoperable with `NumPy` [@harris2020numpy] and `pandas` [@mckinney2010pandas], though keeping metadata arrays aligned becomes the library's responsibility rather than something enforced by the type system. Processing methods return a new `Spectrum` by default to leave the input unchanged, with an in-place option to save memory.

A `SpectrumType` state tracks whether a spectrum is profile, centroid or deconvoluted and rejects invalid operations, such as neutral-mass conversion before deconvolution. Using one `Spectrum` class with a state field makes methods easier to chain than separate classes would, with the tradeoff that invalid operations are caught at run time instead of statically. Physical constants, element data and isobaric-tag definitions come from `tacular` [@tacular].

## Figures

Plotting in spxtacular separates figure layout from rendering, so the same plotting call works with both `Plotly` [@plotly2015] and `Matplotlib` [@hunter2007matplotlib]. Sharing one layout layer keeps figures consistent across backends, though it limits plots to features both libraries support. Supported views cover stick, mirror, fragment-annotated, mass-error, sequence-coverage, faceted, extracted-ion chromatogram and reporter-ion plots, and `compose_figure` combines them into lettered multi-panel figures (\autoref{fig:abstract}). To adjust individual peaks, users can edit the underlying peak table directly to change labels, markers, colors and styling.

## Deconvolution

Isotope-cluster detection follows a greedy, apex-first algorithm related to MS-Deconv [@liu2010msdeconv] and THRASH [@horn2000thrash]. Each iteration selects the most intense unassigned peak in the observed spectrum as a seed and evaluates candidate charge states to determine its charge. For each candidate charge, spxtacular computes a theoretical isotope distribution from an analyte-specific average elemental composition using a BRAIN-style recurrence [@dittwald2014brain], with built-in models for peptides, glycans, lipids, DNA and RNA as well as custom compositions. The seed is then aligned to the apex of that theoretical envelope, or to a neighboring isotope of similar abundance to account for intensity noise. Observed peaks are then matched outward from the seed against the remaining theoretical isotopes within mass-error, relative-abundance and optional ion-mobility tolerances. Each match is scored against the theoretical envelope with the Bhattacharyya coefficient, where missing peaks and excess observed intensity lower the score, and missing isotopes above a user-set detection threshold carry an extra penalty. Because alignment starts at the apex rather than the first peak, the algorithm can still infer the monoisotopic m/z when that peak is absent. Scoring one seed at a time, rather than fitting all charge-state hypotheses globally, keeps deconvolution fast and traces every assignment to a single seed and score, but resolves a crowded region locally rather than jointly.

## Scoring

spxtacular evaluates fragment-ion matches using summary metrics (matched-ion fraction and mass-error statistics) and scores, including the normalized spectral contrast angle [@toprak2014spectralangle] and a base-10 hyperscore. The hyperscore follows the dot-product and factorial structure of `X!Tandem` [@craig2004tandem], using unit theoretical intensities and counting each matched observed peak once in the intensity term and each fragment position once per ion series. For spectrum-to-spectrum comparison, spxtacular implements cosine, modified-cosine [@watrous2012networking] and spectral-entropy [@li2021entropy] similarity.

## Reporter-ion quantification

spxtacular quantifies reporter ions from tandem mass tags (TMT and TMTpro) [@thompson2003tmt] and iTRAQ [@ross2004itraq] reagents. `extract_reporter_ions` takes the most intense peak within a tolerance of each channel's reporter m/z, and `reporter_ion_table` collects intensities across spectra with one row per spectrum. Optional isotope-impurity correction builds an impurity matrix from the reagent lot sheet and solves the system by non-negative least squares, preventing negative intensities.

## Readers

`Reader` picks the right parser from the input path suffix, supporting Bruker timsTOF `.d` directories, mzML files [@martens2011mzml], Thermo `.raw` files and MGF, MS2 or MSP peak lists. Every parser returns the same `MsnSpectrum` object (a `Spectrum` with acquisition metadata attached). Spectra can be fetched by scan number or native identifier, letting users link search-engine output tables directly back to their raw spectra. Under the hood, the mzML and Bruker parsers use the companion packages `mzmlpy` [@mzmlpy] and `tdfpy` [@tdfpy], which decodes `.d` folders in pure Python without Bruker's native library. Thermo `.raw` files are read through the optional `fisher-py` package [@fisherpy], which wraps Thermo's `RawFileReader` .NET assemblies and needs a .NET runtime.

## Interoperability

spxtacular uses HUPO Proteomics Standards Initiative formats across annotation, spectral libraries and public data access. Fragment generation relies on `peptacular` [@peptacular] with ProForma notation [@leduc2022proforma], and `paftacular` [@paftacular] labels matched peaks in mzPAF [@klein2024mzpaf]. Spectral libraries are read and written in mzSpecLib 1.0 [@klein2024mzpaf], and public spectra can be fetched by Universal Spectrum Identifier [@deutsch2021usi]. The optional `spectrl` package [@spectrl] encodes a spectrum as a URL-safe token.

For Python pipelines, bidirectional converters connect spxtacular with `matchms` and `spectrum_utils`, letting users read vendor data, centroid and deconvolute in spxtacular before handing spectra off. Because neither package stores all of spxtacular's per-peak fields natively, `to_matchms` saves charge, isotope score and ion mobility in the `matchms` metadata dictionary, while the `spectrum_utils` converters warn whenever a field has no counterpart in its model.

# Research impact statement

spxtacular powers the processing and plotting behind [`Spectra`](https://spectra.tacular.dev/), a public interactive spectrum viewer. Using the URL-safe tokens from `spectrl`, `to_spectrl_url` turns a spectrum into a link that the viewer decodes in the browser, so it can be shared with a colleague or cited in a manuscript without attaching a file or sending data to a server. In ongoing covalent protein painting [@son2023cpp] work on transthyretin amyloidosis, spxtacular is used to calculate the proportion of each peptidoform in chimeric spectra of positional isomers, where the same peptide carries a heavy lysine label on one of its two lysines. Preliminary results from that study were presented at ASMS 2026 [@pankow2026asms].

# AI usage disclosure

During the preparation of this work, the authors used generative AI models from Anthropic (Claude via Claude Code), Google (Gemini via Antigravity) and OpenAI (ChatGPT and Codex), along with their respective web chat interfaces. These tools assisted with code implementation, testing, documentation and manuscript drafting and editing. Human authors made all primary architectural and design decisions, and thoroughly reviewed, modified and validated all AI-generated code and text through manual inspection and automated tests. The authors take full responsibility for the software and the publication.

# Author contributions

Patrick T. Garrett designed and implemented the library and drafted the manuscript. John R. Yates III directed the project and revised the manuscript.

# Conflicts of interest

The authors declare no competing financial interests.

# Acknowledgements

We thank Claire Delahunty, Ph.D., for a careful reading of the manuscript. This work was supported by the U.S. National Institutes of Health (grants R01 HL165168, R01 AG077046, R01 MH100175 and R01 AG075862 to J.R.Y.) and by the Skaggs Graduate School of Chemical and Biological Sciences at The Scripps Research Institute (P.T.G.).

# References
