# NLU notebooks

The reproducible selected experiment is **T36-B**: DistilBERT shared encoder, Intent+BIO, WordPiece Viterbi decoding. It uses synthetic T34 training 6k, 2,250 steps.

Historical T14–T36 executed Colab notebooks are preserved in the project Google Drive `02-experiments/nlu`, not deleted. The selected standalone B-only recovery notebook is prepared separately for a later reviewed import.

Do NOT commit trained `.pt` or model ZIPs here. Keep their checksums and Drive release links in docs/manifests. Dataset JSONL is stored in Google Drive `01-datasets/processed/v001/nlu` while lightweight schemas/generators belong in Git.
