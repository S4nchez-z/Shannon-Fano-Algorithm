from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from PIL import Image


EXPECTED_SIZE = (100, 100)
INPUT_DIR_DEFAULT = "test_images"
DIR_DECODE_ENCODE = "1.Decode_encode"
DIR_STATISTICS = "2.Statistics"
DIR_MODEL_GRAPH = "3.Model_graph"
SUPPORTED_EXTENSIONS = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}
PIXEL_MAPPING_TEXT = "0 = белый пиксель, 1 = чёрный пиксель"


@dataclass
class FanoNode:
    total_freq: int
    symbol: Optional[int] = None
    freq: Optional[int] = None
    left: Optional["FanoNode"] = None
    right: Optional["FanoNode"] = None
    code: str = ""

# Вспомогательные функции

def safe_fragment(text: str) -> str:
    text = text.strip().replace(" ", "_")
    text = re.sub(r'[\\/:*?"<>|]+', "_", text)
    return text or "unknown"


def entropy_binary(black_count: int, white_count: int) -> float:
    total = black_count + white_count
    if total == 0:
        return 0.0

    def term(count: int) -> float:
        if count == 0:
            return 0.0
        p = count / total
        return -p * math.log2(p)

    return term(black_count) + term(white_count)


def iter_image_files(input_dir: Path) -> List[Path]:
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Папка с изображениями не найдена: {input_dir}")
    files = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    )
    if not files:
        raise FileNotFoundError(
            f"В папке {input_dir} нет изображений поддерживаемых форматов: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return files


def load_binary_image(image_path: Path, expected_size: Tuple[int, int] = EXPECTED_SIZE) -> Tuple[List[List[int]], int, int]:
    with Image.open(image_path) as img:
        gray = img.convert("L")
        width, height = gray.size
        if (width, height) != expected_size:
            raise ValueError(
                f"Файл {image_path.name}: ожидается размер {expected_size[0]}x{expected_size[1]}, "
                f"получен {width}x{height}"
            )
        pixels = list(gray.tobytes())

    # 1 = чёрный, 0 = белый
    bits = [1 if px < 128 else 0 for px in pixels]
    matrix = [bits[i * width:(i + 1) * width] for i in range(height)]
    return matrix, width, height


def flatten_matrix(matrix: Sequence[Sequence[int]]) -> List[int]:
    return [value for row in matrix for value in row]


def bits_to_rows(matrix: Sequence[Sequence[int]]) -> List[str]:
    return ["".join(map(str, row)) for row in matrix]


def extract_runs(bits: Sequence[int]) -> List[Tuple[int, int]]:
    if not bits:
        return []

    runs: List[Tuple[int, int]] = []
    current_color = bits[0]
    length = 1

    for bit in bits[1:]:
        if bit == current_color:
            length += 1
        else:
            runs.append((current_color, length))
            current_color = bit
            length = 1

    runs.append((current_color, length))
    return runs


def split_run_lengths(runs: Sequence[Tuple[int, int]]) -> Tuple[List[int], List[int]]:
    black_lengths = [length for color, length in runs if color == 1]
    white_lengths = [length for color, length in runs if color == 0]
    return black_lengths, white_lengths


def distribution(lengths: Sequence[int]) -> Dict[int, int]:
    return dict(sorted(Counter(lengths).items()))


def series_statistics(lengths: Sequence[int]) -> Dict[str, object]:
    dist = distribution(lengths)
    if not lengths:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "avg": 0.0,
            "distribution": dist,
        }
    return {
        "count": len(lengths),
        "min": min(lengths),
        "max": max(lengths),
        "avg": sum(lengths) / len(lengths),
        "distribution": dist,
    }

# Алгоритм Шеннона-Фано

def best_split_index(items: Sequence[Tuple[int, int]]) -> int:
    total = sum(freq for _, freq in items)
    left_sum = 0
    best_index = 1
    best_diff = float("inf")

    for i in range(1, len(items)):
        left_sum += items[i - 1][1]
        right_sum = total - left_sum
        diff = abs(left_sum - right_sum)
        if diff < best_diff:
            best_diff = diff
            best_index = i

    return best_index


def build_fano_tree(items: Sequence[Tuple[int, int]]) -> Optional[FanoNode]:
    if not items:
        return None

    total_freq = sum(freq for _, freq in items)
    if len(items) == 1:
        symbol, freq = items[0]
        return FanoNode(total_freq=total_freq, symbol=symbol, freq=freq)

    split_index = best_split_index(items)
    left_items = items[:split_index]
    right_items = items[split_index:]

    return FanoNode(
        total_freq=total_freq,
        left=build_fano_tree(left_items),
        right=build_fano_tree(right_items),
    )


def assign_codes(node: Optional[FanoNode], prefix: str, codes: Dict[int, str]) -> None:
    if node is None:
        return

    if node.symbol is not None:
        node.code = prefix or "0"
        codes[node.symbol] = node.code
        return

    assign_codes(node.left, prefix + "0", codes)
    assign_codes(node.right, prefix + "1", codes)


def make_fano_codes(lengths: Sequence[int]) -> Tuple[Optional[FanoNode], Dict[int, str], Dict[int, int]]:
    freq_map = Counter(lengths)
    items = sorted(freq_map.items(), key=lambda pair: (-pair[1], pair[0]))
    tree = build_fano_tree(items)
    codes: Dict[int, str] = {}
    assign_codes(tree, "", codes)
    return tree, codes, dict(items)


def encode_sequence(lengths: Sequence[int], codes: Dict[int, str]) -> Tuple[List[str], str]:
    chunks = [codes[length] for length in lengths]
    return chunks, "".join(chunks)


def decode_sequence(bitstream: str, codes: Dict[int, str]) -> List[int]:
    if not bitstream:
        return []
    reverse_codes = {code: symbol for symbol, code in codes.items()}
    decoded: List[int] = []
    buffer = ""

    for bit in bitstream:
        buffer += bit
        if buffer in reverse_codes:
            decoded.append(reverse_codes[buffer])
            buffer = ""

    if buffer:
        raise ValueError(f"Остался недекодированный хвост: {buffer}")

    return decoded


def reconstruct_bits(
    start_color: int,
    total_runs: int,
    black_lengths: Sequence[int],
    white_lengths: Sequence[int],
) -> List[int]:
    if total_runs == 0:
        return []

    result: List[int] = []
    black_index = 0
    white_index = 0
    current_color = start_color

    for _ in range(total_runs):
        if current_color == 1:
            if black_index >= len(black_lengths):
                raise ValueError("Недостаточно длин чёрных серий для восстановления")
            run_length = black_lengths[black_index]
            black_index += 1
        else:
            if white_index >= len(white_lengths):
                raise ValueError("Недостаточно длин белых серий для восстановления")
            run_length = white_lengths[white_index]
            white_index += 1

        result.extend([current_color] * run_length)
        current_color = 1 - current_color

    if black_index != len(black_lengths) or white_index != len(white_lengths):
        raise ValueError("Не все серии были использованы при восстановлении")

    return result

# Работа с графами дерева

def build_nx_tree(root: Optional[FanoNode], empty_label: str = "EMPTY") -> Tuple[nx.DiGraph, int]:
    graph = nx.DiGraph()
    counter = {"value": 0}

    def next_id() -> int:
        counter["value"] += 1
        return counter["value"]

    if root is None:
        node_id = next_id()
        graph.add_node(node_id, label=empty_label)
        return graph, node_id

    def visit(node: FanoNode) -> int:
        node_id = next_id()
        if node.symbol is None:
            label = f"sum={node.total_freq}"
        else:
            label = f"len={node.symbol}\nfreq={node.freq}\ncode={node.code}"
        graph.add_node(node_id, label=label)

        if node.left is not None:
            left_id = visit(node.left)
            graph.add_edge(node_id, left_id, label="0")
        if node.right is not None:
            right_id = visit(node.right)
            graph.add_edge(node_id, right_id, label="1")
        return node_id

    root_id = visit(root)
    return graph, root_id


def tree_depth(graph: nx.DiGraph, root: int) -> int:
    if graph.out_degree(root) == 0:
        return 1
    return 1 + max(tree_depth(graph, child) for child in graph.successors(root))


def count_leaves(graph: nx.DiGraph, root: int) -> int:
    children = list(graph.successors(root))
    if not children:
        return 1
    return sum(count_leaves(graph, child) for child in children)


def tree_positions_vertical(
    graph: nx.DiGraph,
    root: int,
    x_spacing: float = 3.4,
    y_spacing: float = 2.8,
) -> Dict[int, Tuple[float, float]]:
    positions: Dict[int, Tuple[float, float]] = {}
    next_leaf_x = [0.0]

    def walk(node: int, depth: int) -> float:
        children = list(graph.successors(node))
        if not children:
            x = next_leaf_x[0]
            positions[node] = (x * x_spacing, -depth * y_spacing)
            next_leaf_x[0] += 1.0
            return x

        child_xs = [walk(child, depth + 1) for child in children]
        x = sum(child_xs) / len(child_xs)
        positions[node] = (x * x_spacing, -depth * y_spacing)
        return x

    walk(root, 0)
    return positions


def save_tree_graph(root: Optional[FanoNode], png_path: Path, graphml_path: Path, title: str) -> None:
    graph, root_id = build_nx_tree(root)
    positions = tree_positions_vertical(graph, root_id)
    depth = tree_depth(graph, root_id)
    leaves = count_leaves(graph, root_id)
    total_nodes = graph.number_of_nodes()

    fig_width = max(14, leaves * 1.8)
    fig_height = max(10, depth * 2.8)
    plt.figure(figsize=(fig_width, fig_height))
    labels = nx.get_node_attributes(graph, "label")
    edge_labels = nx.get_edge_attributes(graph, "label")

    nx.draw_networkx_nodes(graph, positions, node_size=8000, node_color = "blue")
    nx.draw_networkx_edges(graph, positions, arrows=True, arrowsize=16, min_target_margin=18)
    nx.draw_networkx_labels(
        graph,
        positions,
        labels=labels,
        font_size=8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="purple", alpha=0.9),
    )
    nx.draw_networkx_edge_labels(graph, positions, edge_labels=edge_labels, font_size=10, label_pos=0.5)

    plt.title(title)
    plt.axis("off")
    plt.margins(x=0.12, y=0.15)
    plt.tight_layout()
    plt.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close()

    writer = getattr(nx, "write_graphml_xml", None)
    try:
        if writer is not None:
            writer(graph, graphml_path)
        else:
            nx.write_graphml(graph, graphml_path)
    except Exception as exc:
        graphml_path.with_suffix(".txt").write_text(
            f"Не удалось сохранить GraphML: {exc}\n", encoding="utf-8"
        )
# Запись файлов результата

def write_original_file(path: Path, image_name: str, matrix: Sequence[Sequence[int]], flat_bits: Sequence[int]) -> None:
    rows = bits_to_rows(matrix)
    text = [
        f"Файл изображения: {image_name}",
        f"Кодировка пикселей: {PIXEL_MAPPING_TEXT}",
        f"Размер: {len(matrix[0])}x{len(matrix)}",
        "",
        "Матрица 0/1 (по 100 бит на строку):",
        *rows,
        "",
        "Развёрнутая последовательность (row-major order):",
        "".join(map(str, flat_bits)),
        "",
    ]
    path.write_text("\n".join(text), encoding="utf-8")


def write_encoded_file(
    path: Path,
    image_name: str,
    color_title: str,
    lengths: Sequence[int],
    freq_map: Dict[int, int],
    codes: Dict[int, str],
    chunks: Sequence[str],
    bitstream: str,
    start_color: int,
) -> None:
    lines = [
        f"Файл изображения: {image_name}",
        f"Тип серий: {color_title}",
        f"Первая серия в общем потоке: {'чёрная' if start_color == 1 else 'белая'}",
        "",
    ]

    if not lengths:
        lines.extend([
            "Серии данного цвета отсутствуют.",
            "",
            "Закодированная последовательность: <пусто>",
        ])
        path.write_text("\n".join(lines), encoding="utf-8")
        return

    lines.extend([
        "Длины серий в порядке появления:",
        " ".join(map(str, lengths)),
        "",
        "Частоты символов (длина серии -> сколько раз встретилась):",
    ])
    for symbol, freq in sorted(freq_map.items()):
        lines.append(f"{symbol} -> {freq}")

    lines.extend([
        "",
        "Таблица кодов Фано (длина серии -> код):",
    ])
    for symbol, code in sorted(codes.items()):
        lines.append(f"{symbol} -> {code}")

    lines.extend([
        "",
        "Кодовые слова в порядке появления:",
        " ".join(chunks),
        "",
        "Итоговая закодированная последовательность:",
        bitstream,
        "",
    ])

    path.write_text("\n".join(lines), encoding="utf-8")


def write_decoded_file(path: Path, image_name: str, width: int, decoded_bits: Sequence[int], match: bool) -> None:
    rows = ["".join(map(str, decoded_bits[i:i + width])) for i in range(0, len(decoded_bits), width)]
    text = [
        f"Файл изображения: {image_name}",
        f"Совпадение с оригиналом: {'ДА' if match else 'НЕТ'}",
        "",
        "Восстановленный двоичный код:",
        *rows,
        "",
        "Развёрнутая последовательность:",
        "".join(map(str, decoded_bits)),
        "",
    ]
    path.write_text("\n".join(text), encoding="utf-8")


def format_distribution(dist: Dict[int, int]) -> List[str]:
    if not dist:
        return ["нет данных"]
    return [f"{length} -> {count}" for length, count in dist.items()]


def write_statistics_file(
    path: Path,
    image_name: str,
    width: int,
    height: int,
    black_pixels: int,
    white_pixels: int,
    runs: Sequence[Tuple[int, int]],
    black_stats: Dict[str, object],
    white_stats: Dict[str, object],
    entropy_value: float,
    decode_match: bool,
) -> None:
    start_color = runs[0][0] if runs else None
    uniform_hint = "Изображение состоит только из чёрных пикселей." if black_pixels == width * height else ("Изображение состоит только из белых пикселей." if white_pixels == width * height else "Изображение содержит и чёрные, и белые пиксели.")
    text = [
        f"Файл изображения: {image_name}",
        f"Размер: {width}x{height}",
        f"Кодировка пикселей: {PIXEL_MAPPING_TEXT}",
        "",
        "[Общая статистика]",
        f"Общее количество пикселей: {width * height}",
        f"Количество чёрных пикселей: {black_pixels}",
        f"Количество белых пикселей: {white_pixels}",
        f"Энтропия изображения (бит/пиксель): {entropy_value:.6f}",
        f"Тип изображения: {uniform_hint}",
        "",
        "[Информация о сериях]",
        f"Всего серий пикселей: {len(runs)}",
        f"Количество чёрных серий: {sum(1 for color, _ in runs if color == 1)}",
        f"Количество белых серий: {sum(1 for color, _ in runs if color == 0)}",
        f"Первая серия: {'чёрная' if start_color == 1 else 'белая' if start_color == 0 else 'нет данных'}",
        "",
        "[Статистика по чёрным сериям]",
        f"Минимальная длина: {black_stats['min'] if black_stats['min'] is not None else 'нет данных'}",
        f"Максимальная длина: {black_stats['max'] if black_stats['max'] is not None else 'нет данных'}",
        f"Средняя длина: {black_stats['avg']:.6f}" if black_stats['count'] else "Средняя длина: нет данных",
        "Распределение длин:",
        *format_distribution(black_stats["distribution"]),
        "",
        "[Статистика по белым сериям]",
        f"Минимальная длина: {white_stats['min'] if white_stats['min'] is not None else 'нет данных'}",
        f"Максимальная длина: {white_stats['max'] if white_stats['max'] is not None else 'нет данных'}",
        f"Средняя длина: {white_stats['avg']:.6f}" if white_stats['count'] else "Средняя длина: нет данных",
        "Распределение длин:",
        *format_distribution(white_stats["distribution"]),
        "",
        "[Проверка декодирования]",
        f"Восстановление совпало с оригиналом: {'ДА' if decode_match else 'НЕТ'}",
        "",
    ]
    path.write_text("\n".join(text), encoding="utf-8")


def write_summary_file(path: Path, processed: List[str], failed: List[str], output_dir: Path) -> None:
    lines = [
        f"Результаты сохранены в: {output_dir.resolve()}",
        f"Успешно обработано файлов: {len(processed)}",
        f"Файлы с ошибками: {len(failed)}",
        "",
        "Успешно обработанные изображения:",
        *([f"- {name}" for name in processed] if processed else ["- нет"]),
        "",
        "Ошибки:",
        *([f"- {item}" for item in failed] if failed else ["- нет"]),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")

# Основная логика

def ensure_output_structure(base_output: Path) -> Dict[str, Path]:
    decode_dir = base_output / DIR_DECODE_ENCODE
    stats_dir = base_output / DIR_STATISTICS
    graph_dir = base_output / DIR_MODEL_GRAPH

    for directory in (base_output, decode_dir, stats_dir, graph_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return {
        "base": base_output,
        "decode": decode_dir,
        "stats": stats_dir,
        "graph": graph_dir,
    }


def process_image(image_path: Path, output_dirs: Dict[str, Path]) -> None:
    matrix, width, height = load_binary_image(image_path)
    flat_bits = flatten_matrix(matrix)
    black_pixels = sum(flat_bits)
    white_pixels = len(flat_bits) - black_pixels

    runs = extract_runs(flat_bits)
    black_lengths, white_lengths = split_run_lengths(runs)

    # Корректно обрабатываем крайний случай полностью белого или полностью чёрного изображения:
    # одна последовательность серий будет непустой, а другая останется пустой.

    black_tree, black_codes, black_freq = make_fano_codes(black_lengths)
    white_tree, white_codes, white_freq = make_fano_codes(white_lengths)

    black_chunks, black_bitstream = encode_sequence(black_lengths, black_codes)
    white_chunks, white_bitstream = encode_sequence(white_lengths, white_codes)

    decoded_black_lengths = decode_sequence(black_bitstream, black_codes)
    decoded_white_lengths = decode_sequence(white_bitstream, white_codes)

    start_color = runs[0][0] if runs else 0
    reconstructed_bits = reconstruct_bits(start_color, len(runs), decoded_black_lengths, decoded_white_lengths)
    decode_match = reconstructed_bits == flat_bits

    black_stats = series_statistics(black_lengths)
    white_stats = series_statistics(white_lengths)
    image_entropy = entropy_binary(black_pixels, white_pixels)

    stem = image_path.stem

    write_original_file(
        output_dirs["decode"] / f"{stem}_original_bits.txt",
        image_path.name,
        matrix,
        flat_bits,
    )
    write_encoded_file(
        output_dirs["decode"] / f"{stem}_black_encoded.txt",
        image_path.name,
        "чёрные серии",
        black_lengths,
        black_freq,
        black_codes,
        black_chunks,
        black_bitstream,
        start_color,
    )
    write_encoded_file(
        output_dirs["decode"] / f"{stem}_white_encoded.txt",
        image_path.name,
        "белые серии",
        white_lengths,
        white_freq,
        white_codes,
        white_chunks,
        white_bitstream,
        start_color,
    )
    write_decoded_file(
        output_dirs["decode"] / f"{stem}_decoded_bits.txt",
        image_path.name,
        width,
        reconstructed_bits,
        decode_match,
    )

    write_statistics_file(
        output_dirs["stats"] / f"{stem}_statistics.txt",
        image_path.name,
        width,
        height,
        black_pixels,
        white_pixels,
        runs,
        black_stats,
        white_stats,
        image_entropy,
        decode_match,
    )

    save_tree_graph(
        black_tree,
        output_dirs["graph"] / f"{stem}_black_tree.png",
        output_dirs["graph"] / f"{stem}_black_tree.graphml",
        title=f"Fano tree for black runs: {image_path.name}",
    )
    save_tree_graph(
        white_tree,
        output_dirs["graph"] / f"{stem}_white_tree.png",
        output_dirs["graph"] / f"{stem}_white_tree.graphml",
        title=f"Fano tree for white runs: {image_path.name}",
    )


def build_output_dir_name(fio: str, group: str) -> str:
    return f"result_{safe_fragment(fio)}_{safe_fragment(group)}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Обработка чёрно-белых изображений 100x100: статистика, кодирование серий по Шеннону-Фано, "
            "восстановление и построение деревьев."
        )
    )
    parser.add_argument("--input", default=INPUT_DIR_DEFAULT, help="Папка с исходными изображениями")
    parser.add_argument(
        "--output-root",
        default="."
    )

    args = parser.parse_args()

    input_dir = Path(args.input)
    base_output = Path(args.output_root)
    output_dirs = ensure_output_structure(base_output)

    processed: List[str] = []
    failed: List[str] = []

    for image_path in iter_image_files(input_dir):
        try:
            process_image(image_path, output_dirs)
            processed.append(image_path.name)
            print(f"[OK] {image_path.name}")
        except Exception as exc:
            failed.append(f"{image_path.name}: {exc}")
            print(f"[ERROR] {image_path.name}: {exc}")

    write_summary_file(output_dirs["base"] / "summary.txt", processed, failed, output_dirs["base"])

    if not processed:
        raise RuntimeError("Не удалось обработать ни одного изображения. Подробности смотрите в summary.txt")

    print(f"\nГотово. Результаты сохранены в: {output_dirs['base'].resolve()}")


if __name__ == "__main__":
    main()
