# ===========================================================================
# ADD THIS AS THE LAST CELL OF THE TRAINING NOTEBOOK
#
# For: Member 4 (model development)
# From: Member 6 (application and integration)
#
# The notebook currently trains the model but never saves it, so the weights
# are lost when the Colab session ends and there is nothing to integrate.
# Run this straight after trainer.train().
# ===========================================================================

SAVE_DIR = "distilbert-agnews"

# 1. Save the weights and the tokenizer together. Both are needed: the model
#    alone cannot turn text into tokens.
trainer.save_model(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

# 2. Confirm the category names were saved with the model. If this prints
#    LABEL_0 to LABEL_3, the application cannot tell the categories apart and
#    every prediction will be mislabelled.
from transformers import AutoConfig

print("Category names:", AutoConfig.from_pretrained(SAVE_DIR).id2label)
# Expected: {0: 'World', 1: 'Sports', 2: 'Business', 3: 'Sci/Tech'}

# 3. Check the saved folder has what the application looks for.
import os

files = sorted(os.listdir(SAVE_DIR))
print("Saved files:", files)
assert "config.json" in files, "config.json is missing"
assert any(f.startswith("model") or f.startswith("pytorch_model") for f in files), \
    "No weights file was written"

# 4. Reload it from disk and classify one headline. This proves the saved copy
#    works on its own, rather than relying on the model still in memory.
from transformers import pipeline

reloaded = pipeline("text-classification", model=SAVE_DIR, tokenizer=SAVE_DIR)
print(reloaded("The striker scored twice in the cup final."))
# Expected: a Sports label with high confidence

# 5. Zip it for sharing.
import shutil

shutil.make_archive(SAVE_DIR, "zip", SAVE_DIR)
size_mb = os.path.getsize(SAVE_DIR + ".zip") / 1_000_000
print(f"Ready to download: {SAVE_DIR}.zip ({size_mb:.0f} MB)")

# In Colab, either use the file browser on the left or run:
# from google.colab import files; files.download(SAVE_DIR + ".zip")
