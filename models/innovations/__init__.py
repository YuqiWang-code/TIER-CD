"""Training-only v1_tier mechanisms: ICTPD (prototype surprise) and ECSR (repair).

Both modules are stripped from the deployment state dict; ``models/model.py`` only
constructs them for training arms that enable them.
"""
