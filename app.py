import math
import random

import cv2
import gradio as gr
import numpy as np
import spaces
import torch
from torch.utils._pytree import tree_map
from torchao.quantization import Float8DynamicActivationFloat8WeightConfig
from torchao.quantization import quantize_
from PIL import Image
from diffusers import FlowMatchEulerDiscreteScheduler
import mediapipe as mp

from typing import Any
from typing import Callable
from typing import ParamSpec

from qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
from qwenimage.qwen_fa3_processor import QwenDoubleStreamAttnProcessorFA3
from qwenimage.transformer_qwenimage import QwenImageTransformer2DModel

import glob
import os


P = ParamSpec('P')


TRANSFORMER_IMAGE_SEQ_LENGTH_DIM = torch.export.Dim('image_seq_length')
TRANSFORMER_TEXT_SEQ_LENGTH_DIM = torch.export.Dim('text_seq_length')

TRANSFORMER_DYNAMIC_SHAPES = {
    'hidden_states': {
        1: TRANSFORMER_IMAGE_SEQ_LENGTH_DIM,
    },
    'encoder_hidden_states': {
        1: TRANSFORMER_TEXT_SEQ_LENGTH_DIM,
    },
    'encoder_hidden_states_mask': {
        1: TRANSFORMER_TEXT_SEQ_LENGTH_DIM,
    },
    'image_rotary_emb': ({
        0: TRANSFORMER_IMAGE_SEQ_LENGTH_DIM,
    }, {
        0: TRANSFORMER_TEXT_SEQ_LENGTH_DIM,
    }),
}


INDUCTOR_CONFIGS = {
    'conv_1x1_as_mm': True,
    'epilogue_fusion': False,
    'coordinate_descent_tuning': True,
    'coordinate_descent_check_all_directions': True,
    'max_autotune': True,
    'triton.cudagraphs': True,
}


def optimize_pipeline_(pipeline: Callable[P, Any], *args: P.args, **kwargs: P.kwargs):

    @spaces.GPU(duration=1500)
    def compile_transformer():

        with spaces.aoti_capture(pipeline.transformer) as call:
            pipeline(*args, **kwargs)

        dynamic_shapes = tree_map(lambda t: None, call.kwargs)
        dynamic_shapes |= TRANSFORMER_DYNAMIC_SHAPES

        # quantize_(pipeline.transformer, Float8DynamicActivationFloat8WeightConfig())

        exported = torch.export.export(
            mod=pipeline.transformer,
            args=call.args,
            kwargs=call.kwargs,
            dynamic_shapes=dynamic_shapes,
        )

        return spaces.aoti_compile(exported, INDUCTOR_CONFIGS)

    spaces.aoti_apply(compile_transformer(), pipeline.transformer)

HAIR_IMAGE_DIR = "hair_png"

def list_hair_images():
    files = glob.glob(os.path.join(HAIR_IMAGE_DIR, "*.png"))
    return [os.path.basename(f) for f in files]

def load_hair_image(filename):
    if filename is None:
        return None
    path = os.path.join(HAIR_IMAGE_DIR, filename)
    return Image.open(path).convert("RGB")

# ===============================
# --- Model Loading ---
# ===============================

dtype = torch.bfloat16
device = "cuda" if torch.cuda.is_available() else "cpu"

scheduler_config = {
    "base_image_seq_len": 256,
    "base_shift": math.log(3),
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": math.log(3),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}
scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)

# Wczytanie pipeline
pipe = QwenImageEditPlusPipeline.from_pretrained(
    "Qwen/Qwen-Image-Edit-2509",
    scheduler=scheduler,
    torch_dtype=dtype,
).to(device)

# Zastosowanie LoRA (Lightning 4 kroki)
pipe.load_lora_weights(
    "lightx2v/Qwen-Image-Lightning",
    weight_name="Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors",
    weight_dtype=torch.bfloat16,
)
pipe.fuse_lora(lora_scale=1.0)

pipe.transformer.__class__ = QwenImageTransformer2DModel
pipe.transformer.set_attn_processor(QwenDoubleStreamAttnProcessorFA3())

# ===============================
# --- Constants & Prompts ---
# ===============================

MAX_SEED = np.iinfo(np.int32).max
DEFAULT_SEED = 0
DEFAULT_RANDOMIZE = True
DEFAULT_TRUE_GUIDANCE_SCALE = 1.0
DEFAULT_NUM_INFERENCE_STEPS = 4

# picture1 = fryzura (obraz bazowy), picture2 = twarz
FIXED_PROMPT = (
    "Replace the blurred face in picture1 with the face from picture2."
    "Use only the visible face from picture2, and ignore all the surrounding white areas."
    "Preserve picture1’s hairstyle, head shape, lighting, shadows, and background exactly as they are."
    "Place the new face in the correct position and adjust its size, rotation angle, and perspective so that it matches the original head orientation naturally."
    "Match the inserted face to picture2's skin tone, lighting direction, and contrast."
    "Also adjust the skin tone of the neck and body in picture1 so that it matches the skin tone of the face from picture2 naturally."
    "Blend edges smoothly so the result looks like a single realistic person with no visible editing artifacts."
)

FIXED_NEGATIVE_PROMPT = "blurry, extra lines, color bleeding"

# ===============================
# --- Napisy (PL) ---
# ===============================

TITLE_PL = "Transformacja fryzury"
NOTICE_PL = (
    "Uwaga: Korzystając z tego oprogramowania, przestrzegaj obowiązujących przepisów i upewnij się, że nie naruszasz praw innych osób. "
    "Autor oprogramowania nie ponosi odpowiedzialności za sposób wykorzystania narzędzia przez użytkowników. "
    "Publikując obrazy w internecie (SNS itp.), używaj wyłącznie zdjęć źródłowych fikcyjnych osób wygenerowanych narzędziami do generowania obrazów "
    "i nigdy nie twórz treści typu deepfake, które podszywają się pod inne osoby lub wprowadzają w błąd."
)

LABEL_FACE_INPUT_PL = "Zdjęcie twarzy (picture2)"
LABEL_HAIR_INPUT_PL = "Zdjęcie fryzury (picture1)"
LABEL_ADVANCED_PL = "Ustawienia zaawansowane"
LABEL_SEED_PL = "Seed"
LABEL_RANDOMIZE_SEED_PL = "Losowy seed"
LABEL_TGS_PL = "Skala guidance"
LABEL_STEPS_PL = "Kroki"
LABEL_RUN_PL = "Generuj"
LABEL_OUTPUT_PL = "Obraz wynikowy"
LABEL_STATUS_PL = "Status"

STATUS_OK_PL = "Wygenerowano 1 obraz (PNG)."
ERR_NO_IMG_PL = "Błąd: Prześlij zarówno zdjęcie twarzy, jak i zdjęcie fryzury."


mp_face = mp.solutions.face_mesh

FACE_OVAL = [
    10,338,297,332,284,251,389,356,454,323,361,288,
    397,365,379,378,400,377,152,148,176,149,150,136,
    172,58,132,93,234,127,162,21,54,103,67,109
]

# Punkty reprezentatywne brwi (dolna krawędź)
LEFT_BROW = [105, 66, 107]       # okolice środka lewej brwi
RIGHT_BROW = [334, 293, 300]     # okolice środka prawej brwi


# ===============================
# --- Face Preprocess with OpenCV ---
# ===============================

def preprocess_face(image: Image.Image, target_size: int = 1024) -> Image.Image:
    """
    Wysokiej jakości detekcja twarzy z MediaPipe: kadruje i skaluje obraz tak,
    aby twarz i szyja były w centrum, a wynik był kwadratem.
    """

    face_ratio = 0.6  # udział twarzy w kadrze (0.6 = 60%)

    img_rgb = np.array(image.convert("RGB"))
    h, w, _ = img_rgb.shape

    # OpenCV BGR
    img_bgr = img_rgb[:, :, ::-1]

    # ================================
    # Detekcja twarzy (MediaPipe)
    # ================================
    mp_face = mp.solutions.face_detection
    with mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5) as fd:
        results = fd.process(img_rgb)

    # -----------------------------------------------------------
    # Gdy twarz nie została wykryta: wytnij centralny kwadrat
    # -----------------------------------------------------------
    if not results.detections:
        side = min(w, h)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        crop = img_rgb[y1:y1 + side, x1:x1 + side]
        pil = Image.fromarray(crop).resize((target_size, target_size), Image.LANCZOS)
        return pil

    # ================================
    # Wybierz największą wykrytą twarz (rozmiar bbox)
    # ================================
    detections = results.detections
    def bbox_area(det):
        box = det.location_data.relative_bounding_box
        return box.width * box.height

    det = max(detections, key=bbox_area)
    box = det.location_data.relative_bounding_box

    # MediaPipe zwraca współrzędne znormalizowane 0..1 -> konwersja do pikseli
    x = int(box.xmin * w)
    y = int(box.ymin * h)
    fw = int(box.width * w)
    fh = int(box.height * h)

    # Środek twarzy
    cx = x + fw // 2
    cy = y + fh // 2

    # Lekkie przesunięcie środka twarzy ku górze
    cy_adjusted = cy - int(fh * 0.15)

    # Zakres twarz + szyja (zapas)
    head_top    = max(0,     y - int(fh * 0.3))
    head_bottom = min(h, y + fh + int(fh * 0.4))
    head_left   = max(0,     x - int(fw * 0.3))
    head_right  = min(w, x + fw + int(fw * 0.3))

    head_w = head_right - head_left
    head_h = head_bottom - head_top

    # Skala zależna od rozmiaru twarzy
    desired_face_size = int(target_size * face_ratio)
    scale = desired_face_size / max(fw, fh)

    # Skalowanie całego obrazu
    scaled_w = int(w * scale)
    scaled_h = int(h * scale)
    scaled_img = cv2.resize(img_rgb, (scaled_w, scaled_h), interpolation=cv2.INTER_LANCZOS4)

    # Środek twarzy po skalowaniu
    cx_s = int(cx * scale)
    cy_s = int(cy_adjusted * scale)

    # Przesunięcie, aby wycentrować na kanwie
    offset_x = target_size // 2 - cx_s
    offset_y = target_size // 2 - cy_s

    # Biała kanwa tła
    canvas = np.ones((target_size, target_size, 3), dtype=np.uint8) * 255

    # Współrzędne docelowego wklejenia
    x_start = max(0, offset_x)
    y_start = max(0, offset_y)
    x_end = min(target_size, offset_x + scaled_w)
    y_end = min(target_size, offset_y + scaled_h)

    # Wycięcie z obrazu źródłowego
    src_x1 = max(0, -offset_x)
    src_y1 = max(0, -offset_y)
    src_x2 = src_x1 + (x_end - x_start)
    src_y2 = src_y1 + (y_end - y_start)

    src_x2 = min(src_x2, scaled_w)
    src_y2 = min(src_y2, scaled_h)

    # Wklejenie na kanwę
    canvas[y_start:y_end, x_start:x_end] = scaled_img[src_y1:src_y2, src_x1:src_x2]

    return Image.fromarray(canvas)


# ===============================
# --- Blur Hair Image with face_recognition ---
# ===============================

def blur_face_with_landmarks(image_pil):
    if image_pil is None:
        return None

    img_rgb = np.array(image_pil.convert("RGB"))
    img = img_rgb[:, :, ::-1]  # RGB→BGR
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    with mp_face.FaceMesh(
        static_image_mode=True,
        max_num_faces=5,
        refine_landmarks=True,
    ) as face:

        res = face.process(rgb)

        # Brak twarzy -> rozmyj cały obraz
        if not res.multi_face_landmarks:
            blurred = cv2.GaussianBlur(img, (301, 301), 0)
            return Image.fromarray(blurred[:, :, ::-1])  # BGR→RGB

        output = img.copy()

        for lm in res.multi_face_landmarks:
            L = lm.landmark

            oval = [(int(L[i].x * w), int(L[i].y * h)) for i in FACE_OVAL]

            left_brow = [(int(L[i].x*w), int(L[i].y*h)) for i in LEFT_BROW]
            right_brow = [(int(L[i].x*w), int(L[i].y*h)) for i in RIGHT_BROW]

            brow_center = np.mean(left_brow + right_brow, axis=0)
            chin_center = np.mean(oval[:8], axis=0)
            face_h = np.linalg.norm(brow_center - chin_center)

            offset = int(face_h * 0.12)

            forehead = [(x, y - offset) for (x, y) in left_brow + right_brow]

            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [np.array(oval, np.int32)], 255)

            flood = mask.copy()
            cv2.floodFill(flood, None, seedPoint=(w//2, h//2), newVal=255)

            cv2.fillPoly(flood, [np.array(forehead, np.int32)], 255)

            final_mask = flood

            blurred = cv2.GaussianBlur(output, (301, 301), 0)
            mask3 = cv2.merge([final_mask, final_mask, final_mask])

            output = np.where(mask3 == 255, blurred, output)

        return Image.fromarray(output[:, :, ::-1])


def whiteout_except_face(image_pil):
    if image_pil is None:
        return None

    img_rgb = np.array(image_pil.convert("RGB"))
    img = img_rgb[:, :, ::-1]  # RGB→BGR
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    with mp_face.FaceMesh(
        static_image_mode=True,
        max_num_faces=5,
        refine_landmarks=True,
    ) as face:

        res = face.process(rgb)

        # Brak twarzy -> zamaluj wszystko na biało
        if not res.multi_face_landmarks:
            white_img = np.full_like(img, 255)   # białe tło w BGR
            return Image.fromarray(white_img[:, :, ::-1])  # powrót do RGB

        white_bg = np.full_like(img, 255)
        mask_total = np.zeros((h, w), dtype=np.uint8)

        for lm in res.multi_face_landmarks:
            L = lm.landmark

            oval = [(int(L[i].x * w), int(L[i].y * h)) for i in FACE_OVAL]

            left_brow = [(int(L[i].x * w), int(L[i].y * h)) for i in LEFT_BROW]
            right_brow = [(int(L[i].x * w), int(L[i].y * h)) for i in RIGHT_BROW]
            brow_y = int(np.mean([p[1] for p in left_brow + right_brow]))

            chin_y = int(np.mean([oval[i][1] for i in range(8)]))
            face_h = abs(chin_y - brow_y)

            margin = int(face_h * 0.50)

            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [np.array(oval, np.int32)], 255)

            filled = mask.copy()
            cv2.floodFill(filled, None, seedPoint=(w//2, h//2), newVal=255)

            cut_y = max(brow_y - margin, 0)
            filled[:cut_y, :] = 0

            mask_total = cv2.bitwise_or(mask_total, filled)

        soft_mask = cv2.GaussianBlur(mask_total, (0, 0), 25)

        soft_mask_f = soft_mask.astype(np.float32) / 255.0
        soft_mask_f = cv2.merge([soft_mask_f]*3)

        output = img * soft_mask_f + white_bg * (1.0 - soft_mask_f)
        output = output.astype(np.uint8)

        return Image.fromarray(output[:, :, ::-1])


# ===============================
# --- Unified Inference Function ---
# ===============================

@spaces.GPU()
def infer(
    face_image,
    hair_image,
    seed=DEFAULT_SEED,
    randomize_seed=DEFAULT_RANDOMIZE,
    true_guidance_scale=DEFAULT_TRUE_GUIDANCE_SCALE,
    num_inference_steps=DEFAULT_NUM_INFERENCE_STEPS,
    progress=gr.Progress(track_tqdm=True),
):
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)

    if face_image is None or hair_image is None:
        return None, ERR_NO_IMG_PL

    # --- Konwersja do PIL ---
    if isinstance(face_image, Image.Image):
        face_pil = face_image.convert("RGB")
    else:
        face_pil = Image.open(face_image).convert("RGB")

    # hair_image to wartość z dropdown (nazwa pliku)
    hair_pil = load_hair_image(hair_image)
    if hair_pil is None:
        return None, ERR_NO_IMG_PL

    hair_pil = hair_pil.convert("RGB")


    # --- Kadrowanie i skalowanie tak, aby twarz była w centrum (1024x1024) ---
    face_pil = preprocess_face(face_pil, target_size=1024)
    #hair_pil = preprocess_face(hair_pil, target_size=1024)

    # --- Rozmycie twarzy tylko na obrazie fryzury ---
    hair_pil = blur_face_with_landmarks(hair_pil)

    # --- Na obrazie twarzy: zamaluj wszystko poza twarzą na biało ---
    face_pil = whiteout_except_face(face_pil)

    # Przekazanie do modelu: picture1 = fryzura (z rozmytą twarzą), picture2 = twarz
    pil_images = [hair_pil, face_pil]

    progress(0.4, desc="Generowanie...")
    generator = torch.Generator(device=device).manual_seed(seed)

    result = pipe(
        image=pil_images,
        prompt=FIXED_PROMPT,
        negative_prompt=FIXED_NEGATIVE_PROMPT,
        num_inference_steps=num_inference_steps,
        generator=generator,
        true_cfg_scale=true_guidance_scale,
        num_images_per_prompt=1,
    ).images

    progress(1.0, desc="Gotowe")
    return result[0], STATUS_OK_PL
    #return result[0], STATUS_OK_PL, hair_pil, face_pil

# ===============================
# --- Gradio UI Section ---
# ===============================

css = """
#app-wrap {margin: 0 auto; max-width: 1200px;}
.notice {
  background: #fff8e1;
  border: 1px solid #facc15;
  color: #713f12;
  padding: 12px 14px;
  border-radius: 12px;
  font-weight: 600;
  margin-bottom: 10px;
}
.card {
  background: white;
  border: 1px solid #e5e7eb;
  border-radius: 14px;
  padding: 14px;
  box-shadow: 0 1px 2px rgba(0,0,0,0.04);
}
"""

with gr.Blocks(css=css, theme=gr.themes.Soft()) as demo:
    title_md = gr.Markdown(TITLE_PL)
    notice_html = gr.HTML(f"<div class='notice'>{NOTICE_PL}</div>")

    with gr.Column(elem_id="app-wrap"):
        with gr.Row():
            with gr.Column(scale=1):
                hair_dropdown = gr.Dropdown(
                    label=LABEL_HAIR_INPUT_PL,
                    choices=list_hair_images(),
                    value=None,
                )

                hair_preview = gr.Image(
                    label="Podgląd fryzury",
                    type="pil",
                    height=320,
                    interactive=False,
                )

                face_image = gr.Image(
                    label=LABEL_FACE_INPUT_PL,
                    type="pil",
                    height=320,
                )

            with gr.Column(scale=1, elem_classes=["card"]):
                with gr.Accordion(LABEL_ADVANCED_PL, open=False):
                    seed = gr.Slider(
                        label=LABEL_SEED_PL,
                        minimum=0,
                        maximum=MAX_SEED,
                        step=1,
                        value=DEFAULT_SEED,
                    )
                    randomize_seed = gr.Checkbox(
                        label=LABEL_RANDOMIZE_SEED_PL,
                        value=DEFAULT_RANDOMIZE,
                    )
                    true_guidance_scale = gr.Slider(
                        label=LABEL_TGS_PL,
                        minimum=1.0,
                        maximum=10.0,
                        step=0.1,
                        value=DEFAULT_TRUE_GUIDANCE_SCALE,
                    )
                    num_inference_steps = gr.Slider(
                        label=LABEL_STEPS_PL,
                        minimum=1,
                        maximum=40,
                        step=1,
                        value=DEFAULT_NUM_INFERENCE_STEPS,
                    )
                run_button = gr.Button(LABEL_RUN_PL, variant="primary")

        result_image = gr.Image(
            label=LABEL_OUTPUT_PL,
            type="pil",
            format="png",
            height=520,
            show_download_button=True,
        )


       
        status_text = gr.Textbox(label=LABEL_STATUS_PL, interactive=False)
    
    def update_hair_preview(selected):
        if selected is None:
            return None
        return load_hair_image(selected)

    hair_dropdown.change(
        fn=update_hair_preview,
        inputs=[hair_dropdown],
        outputs=[hair_preview],
    )

    run_button.click(
        fn=infer,
        inputs=[
            face_image,
            hair_dropdown,
            seed,
            randomize_seed,
            true_guidance_scale,
            num_inference_steps,
        ],
        outputs=[result_image, status_text],
    )
if __name__ == "__main__":
    demo.launch()
