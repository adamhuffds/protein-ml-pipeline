"""Feature generation: turn a protein sequence into numbers a model can use.

One module per feature family. Every feature is a function of the sequence alone, so
features are stored per UniProt accession and never see a label.
"""
