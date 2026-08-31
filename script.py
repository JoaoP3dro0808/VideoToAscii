#!/usr/bin/env python3
"""
video_to_ascii.py
------------------
Converte um vídeo em um vídeo "feito de ASCII": cada frame é transformado
em texto ASCII e depois esse texto é renderizado de volta como imagem,
formando um novo vídeo.

Uso básico:
    python video_to_ascii.py entrada.mp4 saida.mp4

Opções úteis:
    python video_to_ascii.py entrada.mp4 saida.mp4 --cols 160 --color --font-size 10

Requisitos:
    pip install opencv-python pillow numpy

Áudio:
    O script tenta remixar o áudio original no vídeo final usando o
    'ffmpeg' do sistema (se estiver instalado). Se não encontrar o ffmpeg,
    gera o vídeo apenas com a imagem (sem áudio) e avisa no terminal.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Conjunto de caracteres do mais "vazio" (escuro) ao mais "denso" (claro)
ASCII_CHARS = "@%#*+=-:. "


def find_monospace_font(size: int) -> ImageFont.FreeTypeFont:
    """Tenta localizar uma fonte monoespaçada disponível no sistema."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "DejaVuSansMono.ttf",
        "Consolas.ttf",
        "cour.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    # Fallback: fonte padrão do Pillow (não é monoespaçada de verdade,
    # mas evita que o script quebre caso nenhuma fonte seja encontrada)
    print("Aviso: fonte monoespaçada não encontrada, usando fonte padrão do Pillow.")
    return ImageFont.load_default()


def frame_to_ascii_matrix(frame_gray: np.ndarray, cols: int, char_aspect: float) -> np.ndarray:
    """
    Redimensiona o frame em tons de cinza para uma grade de `cols` colunas
    e retorna uma matriz 2D de índices (0..len(ASCII_CHARS)-1).
    """
    height, width = frame_gray.shape
    aspect_ratio = height / width
    # Caracteres de fonte geralmente são mais altos que largos, então
    # compensamos o número de linhas com char_aspect (~0.5 costuma ficar bom).
    rows = max(1, int(cols * aspect_ratio * char_aspect))

    resized = cv2.resize(frame_gray, (cols, rows), interpolation=cv2.INTER_AREA)

    # Mapeia intensidade de pixel (0-255) para índice de caractere
    indices = (resized.astype(np.float32) / 255.0 * (len(ASCII_CHARS) - 1)).astype(np.int32)
    return indices


def render_ascii_frame(
    indices: np.ndarray,
    color_frame: np.ndarray | None,
    font: ImageFont.FreeTypeFont,
    char_w: int,
    char_h: int,
    bg_color=(0, 0, 0),
) -> Image.Image:
    """Renderiza a matriz de caracteres ASCII como uma imagem PIL."""
    rows, cols = indices.shape
    img_w = cols * char_w
    img_h = rows * char_h

    img = Image.new("RGB", (img_w, img_h), color=bg_color)
    draw = ImageDraw.Draw(img)

    use_color = color_frame is not None

    for y in range(rows):
        for x in range(cols):
            char = ASCII_CHARS[indices[y, x]]
            if char == " ":
                continue
            if use_color:
                # color_frame já foi redimensionado para o mesmo grid (rows, cols)
                b, g, r = color_frame[y, x]
                fill = (int(r), int(g), int(b))
            else:
                fill = (255, 255, 255)
            draw.text((x * char_w, y * char_h), char, font=font, fill=fill)

    return img


def convert_video(
    input_path: str,
    output_path: str,
    cols: int = 120,
    font_size: int = 10,
    use_color: bool = False,
    char_aspect: float = 0.5,
    bg_color=(0, 0, 0),
    keep_audio: bool = True,
):
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Arquivo de entrada não encontrado: {input_path}")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    font = find_monospace_font(font_size)
    # Mede o tamanho de um caractere monoespaçado
    bbox = font.getbbox("M")
    char_w = max(1, bbox[2] - bbox[0])
    char_h = max(1, int((bbox[3] - bbox[1]) * 1.2))  # margem extra entre linhas

    writer = None
    frame_idx = 0

    print(f"Processando '{input_path}' -> '{output_path}'")
    print(f"FPS: {fps:.2f} | Frames totais: {total_frames if total_frames > 0 else '?'}")

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        indices = frame_to_ascii_matrix(gray, cols, char_aspect)

        color_grid = None
        if use_color:
            rows, cols_ = indices.shape
            color_grid = cv2.resize(frame_bgr, (cols_, rows), interpolation=cv2.INTER_AREA)

        ascii_img = render_ascii_frame(indices, color_grid, font, char_w, char_h, bg_color)
        ascii_frame_bgr = cv2.cvtColor(np.array(ascii_img), cv2.COLOR_RGB2BGR)

        if writer is None:
            h, w = ascii_frame_bgr.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        writer.write(ascii_frame_bgr)
        frame_idx += 1

        if total_frames > 0 and frame_idx % 20 == 0:
            pct = 100 * frame_idx / total_frames
            print(f"  {frame_idx}/{total_frames} frames ({pct:.1f}%)", end="\r")

    cap.release()
    if writer is not None:
        writer.release()

    print(f"\nVídeo ASCII (sem áudio) salvo em: {output_path}")

    if keep_audio:
        _mux_audio_if_possible(input_path, output_path)


def _mux_audio_if_possible(original_path: str, video_no_audio_path: str):
    """Usa ffmpeg (se disponível) para copiar o áudio do original para o vídeo ASCII."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("ffmpeg não encontrado no sistema — o vídeo final ficará sem áudio.")
        print("Instale o ffmpeg (ex: 'apt install ffmpeg' ou 'brew install ffmpeg') "
              "e rode o script novamente para incluir o áudio.")
        return

    tmp_output = video_no_audio_path + ".with_audio.mp4"
    cmd = [
        ffmpeg, "-y",
        "-i", video_no_audio_path,
        "-i", original_path,
        "-c:v", "copy",
        "-c:a", "aac",
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-shortest",
        tmp_output,
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        shutil.move(tmp_output, video_no_audio_path)
        print("Áudio original incorporado com sucesso ao vídeo ASCII.")
    except subprocess.CalledProcessError as e:
        print("Não foi possível mesclar o áudio (talvez o vídeo original não tenha "
              "faixa de áudio). Mantendo apenas o vídeo sem áudio.")
        if os.path.exists(tmp_output):
            os.remove(tmp_output)


def parse_args():
    parser = argparse.ArgumentParser(description="Converte um vídeo em vídeo ASCII art.")
    parser.add_argument("input", help="Caminho do vídeo de entrada (ex: entrada.mp4)")
    parser.add_argument("output", help="Caminho do vídeo de saída (ex: saida.mp4)")
    parser.add_argument("--cols", type=int, default=120,
                         help="Número de colunas de caracteres (largura da grade ASCII). Padrão: 120")
    parser.add_argument("--font-size", type=int, default=10,
                         help="Tamanho da fonte em pixels. Padrão: 10")
    parser.add_argument("--color", action="store_true",
                         help="Renderiza os caracteres com a cor original do pixel (em vez de branco no preto)")
    parser.add_argument("--char-aspect", type=float, default=0.5,
                         help="Fator de correção de aspecto dos caracteres (ajuste fino). Padrão: 0.5")
    parser.add_argument("--no-audio", action="store_true",
                         help="Não tenta remuxar o áudio original")
    return parser.parse_args()


def main():
    args = parse_args()
    convert_video(
        input_path=args.input,
        output_path=args.output,
        cols=args.cols,
        font_size=args.font_size,
        use_color=args.color,
        char_aspect=args.char_aspect,
        keep_audio=not args.no_audio,
    )


if __name__ == "__main__":
    main()