"""Load a small ZuCo 2.0 NR sample and build a fixation-level dynamic graph sequence."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from node_features import NodeFeatureExtractor, prepare_eeg

N_ELECTRODES = 105
EEG_SAMPLE_RATE_HZ = 500
DEFAULT_MAT_PATH = Path(__file__).parent / "data" / "resultsYAC_NR.mat"


@dataclass
class FixationGraph:
    """One graph token: EEG during a single word fixation."""

    fixation_index: int
    word_index: int
    word_text: str
    fixation_index_in_word: int
    eeg: np.ndarray  # (n_electrodes, n_samples), microvolts
    node_features: np.ndarray  # (n_electrodes, n_features)
    adjacency: np.ndarray  # (n_electrodes, n_electrodes)


@dataclass
class SentenceGraphSequence:
    """Dynamic graph sequence for one sentence."""

    sentence_index: int
    sentence_text: str
    graphs: list[FixationGraph]


def load_matlab_string(matlab_object: h5py.Dataset) -> str:
    return "".join(chr(int(c)) for c in np.array(matlab_object).flatten())


def extract_all_fixations(
    data_container: h5py.File | h5py.Group,
    word_data_object,
    dtype=np.float32,
) -> list[np.ndarray]:
    word_data = data_container[word_data_object]
    if len(word_data.shape) <= 1:
        return []

    fixations: list[np.ndarray] = []
    for fixation_idx in range(word_data.shape[0]):
        fixation = np.array(data_container[word_data[fixation_idx][0]], dtype=dtype)
        fixations.append(fixation)
    return fixations


def extract_word_order_from_fixations(fixations_order_per_word: list[np.ndarray]) -> list[int]:
    if not fixations_order_per_word:
        return []

    fxs_list = [
        list(fixs.tolist()) if fixs.size else []
        for fixs in fixations_order_per_word
    ]
    n_tot_fixations = sum(len(fixs) for fixs in fxs_list)
    words_fixated_in_order: list[int] = []

    for _ in range(n_tot_fixations):
        mins_per_word_idx = np.array(
            [min(word_fixes) if word_fixes else np.nan for word_fixes in fxs_list]
        )
        next_word_fixated = int(np.nanargmin(mins_per_word_idx))
        fxs_list[next_word_fixated].remove(min(fxs_list[next_word_fixated]))
        words_fixated_in_order.append(next_word_fixated)

    return words_fixated_in_order


def extract_word_level_data(data_container: h5py.File | h5py.Group, word_objects) -> dict:
    available_objects = list(word_objects.keys())
    content_data = word_objects["content"]
    fixations_order_per_word: list[np.ndarray] = []
    word_level_data: dict[int | str, dict] = {}

    if "rawEEG" not in available_objects:
        for word_idx, word_obj in enumerate(content_data):
            word_level_data[word_idx] = {
                "content": load_matlab_string(data_container[word_obj[0]]),
                "RAW_EEG": [],
                "nFix": 0,
            }
        word_level_data["word_reading_order"] = []
        return word_level_data

    raw_data = word_objects["rawEEG"]
    n_fix_data = word_objects["nFixations"]
    fix_positions = word_objects["fixPositions"]

    for word_idx, (raw_eegs_obj, word_obj, n_fix, fix_pos) in enumerate(
        zip(raw_data, content_data, n_fix_data, fix_positions)
    ):
        n_fix_value = int(np.array(data_container[n_fix[0]]).flatten()[0])
        word_level_data[word_idx] = {
            "content": load_matlab_string(data_container[word_obj[0]]),
            "RAW_EEG": extract_all_fixations(data_container, raw_eegs_obj[0]),
            "nFix": n_fix_value,
        }
        fixations_order_per_word.append(np.array(data_container[fix_pos[0]]).flatten())

    word_level_data["word_reading_order"] = extract_word_order_from_fixations(
        fixations_order_per_word
    )
    return word_level_data


def load_sentence_text(sentence_data: h5py.Group, sentence_index: int) -> str:
    content_ref = sentence_data["content"][sentence_index][0]
    return load_matlab_string(sentence_data.file[content_ref])


def fixation_duration_ms(eeg: np.ndarray) -> float:
    eeg = prepare_eeg(eeg)
    return eeg.shape[1] / EEG_SAMPLE_RATE_HZ * 1000


def build_adjacency(eeg: np.ndarray) -> np.ndarray:
    """Functional connectivity as electrode correlation during one fixation."""
    eeg = prepare_eeg(eeg)
    if eeg.ndim != 2 or eeg.shape[0] < 2:
        return np.eye(min(eeg.shape[0], N_ELECTRODES), dtype=np.float32)

    with np.errstate(invalid="ignore"):
        adjacency = np.corrcoef(eeg)
    adjacency = np.nan_to_num(adjacency, nan=0.0)
    np.fill_diagonal(adjacency, 1.0)
    return adjacency.astype(np.float32)


def build_fixation_graph_sequence(
    sentence_data: h5py.Group,
    sentence_index: int,
    node_feature_extractor: NodeFeatureExtractor | None = None,
) -> SentenceGraphSequence:
    sentence_text = load_sentence_text(sentence_data, sentence_index)
    word_ref = sentence_data["word"][sentence_index][0]
    word_level_data = extract_word_level_data(sentence_data.file, sentence_data.file[word_ref])

    node_feature_extractor = node_feature_extractor or NodeFeatureExtractor()

    reading_order = word_level_data["word_reading_order"]
    fixation_counters: dict[int, int] = {}
    graphs: list[FixationGraph] = []

    for fixation_index, word_index in enumerate(reading_order):
        word = word_level_data[word_index]
        fixation_counters.setdefault(word_index, 0)
        fixation_in_word = fixation_counters[word_index]
        fixation_counters[word_index] += 1

        raw_eeg_fixations = word["RAW_EEG"]
        if not raw_eeg_fixations or fixation_in_word >= len(raw_eeg_fixations):
            continue

        eeg = prepare_eeg(raw_eeg_fixations[fixation_in_word])
        if eeg.ndim != 2 or eeg.shape[0] < 2:
            continue

        try:
            node_features = node_feature_extractor.extract(eeg)
        except ValueError:
            continue

        graphs.append(
            FixationGraph(
                fixation_index=fixation_index,
                word_index=word_index,
                word_text=word["content"],
                fixation_index_in_word=fixation_in_word,
                eeg=eeg,
                node_features=node_features,
                adjacency=build_adjacency(eeg),
            )
        )

    return SentenceGraphSequence(
        sentence_index=sentence_index,
        sentence_text=sentence_text,
        graphs=graphs,
    )


def print_sentence_summary(sequence: SentenceGraphSequence) -> None:
    print(f"\nSentence {sequence.sentence_index}")
    print(f"Text: {sequence.sentence_text}")
    print(f"Fixation graphs: {len(sequence.graphs)}")

    if not sequence.graphs:
        print("No fixation graphs extracted (word may have been skipped or file lacks word-level EEG).")
        return

    print("\nFixation order:")
    for graph in sequence.graphs[:10]:
        duration_ms = fixation_duration_ms(graph.eeg)
        print(
            f"  #{graph.fixation_index:02d} | word {graph.word_index:02d} "
            f"'{graph.word_text}' | fixation {graph.fixation_index_in_word} "
            f"| EEG {graph.eeg.shape} | {duration_ms:.0f} ms"
        )
    if len(sequence.graphs) > 10:
        print(f"  ... and {len(sequence.graphs) - 10} more fixations")

    first = sequence.graphs[0]
    print("\nFirst graph token:")
    print(f"  node_features shape: {first.node_features.shape}")
    print(f"  adjacency shape:     {first.adjacency.shape}")
    print(f"  adjacency range:     [{first.adjacency.min():.3f}, {first.adjacency.max():.3f}]")


def _mean_off_diagonal_correlation(adjacency: np.ndarray) -> float:
    mask = ~np.eye(adjacency.shape[0], dtype=bool)
    return float(np.mean(adjacency[mask]))


def visualize_graph_sequence(
    sequence: SentenceGraphSequence,
    *,
    fixation_index: int = 0,
    output_path: Path | None = None,
    show: bool = False,
    max_labels: int = 25,
) -> Path | None:
    """Plot the dynamic graph sequence and one fixation-level graph in detail."""
    if not sequence.graphs:
        print("Skipping visualization: no graphs in sequence.")
        return None

    fixation_index = min(fixation_index, len(sequence.graphs) - 1)
    graph = sequence.graphs[fixation_index]
    mean_correlations = [_mean_off_diagonal_correlation(g.adjacency) for g in sequence.graphs]

    fig = plt.figure(figsize=(14, 10))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.4, 1.4])
    fig.suptitle(
        f"Sentence {sequence.sentence_index} — dynamic fixation graphs\n{sequence.sentence_text[:120]}...",
        fontsize=11,
    )

    # Timeline of fixations in reading order.
    ax_timeline = fig.add_subplot(grid[0, :])
    x = np.arange(len(sequence.graphs))
    y = [g.word_index for g in sequence.graphs]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(sequence.graphs)))
    ax_timeline.scatter(x, y, c=colors, s=70, edgecolors="black", linewidths=0.4)
    for idx, g in enumerate(sequence.graphs[:max_labels]):
        ax_timeline.annotate(
            g.word_text,
            (idx, g.word_index),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=7,
            rotation=35,
        )
    ax_timeline.set_xlabel("Fixation index (reading order)")
    ax_timeline.set_ylabel("Word index")
    ax_timeline.set_title("Dynamic graph sequence")
    ax_timeline.grid(alpha=0.25)

    # Mean pairwise correlation across the sequence.
    ax_seq = fig.add_subplot(grid[1, 0])
    ax_seq.plot(mean_correlations, marker="o", markersize=3, linewidth=1)
    ax_seq.axvline(fixation_index, color="crimson", linestyle="--", linewidth=1, label="highlighted")
    ax_seq.set_xlabel("Fixation index")
    ax_seq.set_ylabel("Mean off-diagonal correlation")
    ax_seq.set_title("Connectivity strength over fixations")
    ax_seq.grid(alpha=0.25)
    ax_seq.legend(fontsize=8)

    # Thresholded network for the selected fixation.
    ax_net = fig.add_subplot(grid[1, 1])
    adjacency = graph.adjacency.copy()
    np.fill_diagonal(adjacency, 0.0)
    threshold = max(0.3, np.percentile(np.abs(adjacency), 95))
    rows, cols = np.where(np.abs(adjacency) >= threshold)
    weights = adjacency[rows, cols]
    theta = np.linspace(0, 2 * np.pi, N_ELECTRODES, endpoint=False)
    node_x = np.cos(theta)
    node_y = np.sin(theta)
    for r, c, w in zip(rows, cols, weights):
        ax_net.plot(
            [node_x[r], node_x[c]],
            [node_y[r], node_y[c]],
            color=plt.cm.coolwarm((w + 1) / 2),
            alpha=0.35,
            linewidth=0.8,
        )
    ax_net.scatter(node_x, node_y, s=12, c="black", zorder=3)
    ax_net.set_title(
        f"Graph #{fixation_index}: '{graph.word_text}' "
        f"(|r| >= {threshold:.2f}, {len(weights)} edges)"
    )
    ax_net.set_aspect("equal")
    ax_net.axis("off")

    # Adjacency heatmap.
    ax_adj = fig.add_subplot(grid[2, 0])
    im = ax_adj.imshow(graph.adjacency, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax_adj.set_title(f"Adjacency matrix — fixation #{fixation_index}")
    ax_adj.set_xlabel("Electrode")
    ax_adj.set_ylabel("Electrode")
    fig.colorbar(im, ax=ax_adj, fraction=0.046, pad=0.04)

    # Node features (bandpowers + CNN embeddings per electrode).
    ax_nodes = fig.add_subplot(grid[2, 1])
    im_nodes = ax_nodes.imshow(graph.node_features, aspect="auto", cmap="magma")
    ax_nodes.set_title("Node features (bandpowers + CNN)")
    ax_nodes.set_xlabel("Feature index")
    ax_nodes.set_ylabel("Electrode")
    fig.colorbar(im_nodes, ax=ax_nodes, fraction=0.046, pad=0.04)

    fig.tight_layout()

    saved_path = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        saved_path = output_path
        print(f"Saved figure: {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect ZuCo 2.0 NR data and build a fixation-level dynamic graph sequence."
    )
    parser.add_argument(
        "--mat-path",
        type=Path,
        default=DEFAULT_MAT_PATH,
        help=f"Path to one subject .mat file (default: {DEFAULT_MAT_PATH})",
    )
    parser.add_argument(
        "--sentence-index",
        type=int,
        default=0,
        help="Zero-based sentence index to inspect (default: 0)",
    )
    parser.add_argument(
        "--num-sentences",
        type=int,
        default=1,
        help="Number of consecutive sentences to inspect (default: 1)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save a figure visualizing the dynamic graph sequence",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure interactively (use with --visualize)",
    )
    parser.add_argument(
        "--fixation-index",
        type=int,
        default=0,
        help="Which fixation graph to highlight in detail (default: 0)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "figures",
        help="Directory for saved figures (default: Final_project/figures)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mat_path = args.mat_path

    if not mat_path.exists():
        raise FileNotFoundError(
            f"ZuCo file not found: {mat_path}\n"
            "Download one subject from OSF -> task1 - NR -> Matlab files, e.g. resultsYAC_NR.mat,\n"
            f"then place it at: {DEFAULT_MAT_PATH}"
        )

    with h5py.File(mat_path, "r") as mat_file:
        sentence_data = mat_file["sentenceData"]
        n_sentences = sentence_data["content"].shape[0]
        print(f"Loaded: {mat_path.name}")
        print(f"Total sentences in file: {n_sentences}")

        end_index = min(args.sentence_index + args.num_sentences, n_sentences)
        sequences: list[SentenceGraphSequence] = []

        for sentence_index in range(args.sentence_index, end_index):
            sequence = build_fixation_graph_sequence(sentence_data, sentence_index)
            sequences.append(sequence)
            print_sentence_summary(sequence)

            if args.visualize:
                figure_path = args.output_dir / f"sentence_{sentence_index:03d}_graphs.png"
                visualize_graph_sequence(
                    sequence,
                    fixation_index=args.fixation_index,
                    output_path=figure_path,
                    show=args.show,
                )

        print("\nReady-to-use output:")
        print(f"  sequences: list[SentenceGraphSequence] with {len(sequences)} sentence(s)")
        if sequences and sequences[0].graphs:
            print(
                "  example access: sequences[0].graphs[t].eeg, "
                "sequences[0].graphs[t].node_features, sequences[0].graphs[t].adjacency"
            )


if __name__ == "__main__":
    main()
