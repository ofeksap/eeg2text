import h5py
import numpy as np

path = r"Final_project\resultsYAK_NR.mat"

with h5py.File(path, "r") as f:
    sd = f["sentenceData"]
    print("Top-level keys:", list(f.keys()))
    print("sentenceData fields:", list(sd.keys()))
    print("Number of sentences:", sd["content"].shape[0])

    # Read sentence text
    i = 2
    text = "".join(chr(c) for c in np.array(f[sd["content"][i][0]]).flatten())
    print("Sentence:", text)

    # Full-sentence EEG
    eeg = np.array(f[sd["rawData"][i][0]])
    print("Sentence EEG shape:", eeg.shape)  # (time_samples, 105)

    # Word-level info
    word_obj = f[sd["word"][i][0]]
    print("Word-level fields:", list(word_obj.keys())[:10], "...")

    for w in range(word_obj["content"].shape[0]):
        word = "".join(chr(c) for c in np.array(f[word_obj["content"][w][0]]).flatten())
        n_fix = np.array(f[word_obj["nFixations"][w][0]])
        print(f"  word {w}: {word!r}, nFixations={n_fix.flatten()}")