import os
import json
from google import genai
from google.genai import types

class GeminiAnalyzer:
    def __init__(self, api_key: str):
        self.api_key = "AIzaSyCudZGS4Ee5RekAbM40y-A1telY4mLGBC8"
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None
        self.model = "gemini-2.0-flash-lite"

    def is_available(self) -> bool:
        return self.client is not None

    def _safe_text(self, response):
        return getattr(response, "text", "") or ""

    def is_cancer_related_image(self, image_bytes: bytes) -> dict:
        """
        Determine if the image is cancer-related for this model's use-case:
        close-up human skin lesion (clinical or dermoscopic) suitable for skin CANCER analysis.
        Returns: {'is_cancer_related': bool, 'confidence': float, 'reason': str}
        If Gemini is unavailable/errors, default to NOT cancer-related (safe).
        """
        if not self.client:
            return {
                'is_cancer_related': False,
                'confidence': 0.0,
                'reason': 'Gemini API not configured'
            }

        try:
            prompt = (
                "Task: Decide if the attached image is CANCER-RELATED for skin cancer analysis.\n"
                "- TRUE when it is a close-up human skin lesion (clinical or dermoscopic photo) suitable for skin cancer assessment.\n"
                "- FALSE for everything else (faces, full-body, pets, objects, documents, rashes not focused as lesions, X-rays, scenery, etc.).\n"
                "Return STRICT JSON with keys: is_cancer_related (true/false), confidence (0..1), reason (short string). "
                "No extra text."
            )

            resp = self.client.models.generate_content(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg'),
                    prompt
                ]
            )
            txt = self._safe_text(resp).strip()

            parsed = None
            try:
                parsed = json.loads(txt)
            except Exception:
                start = txt.find('{')
                end = txt.rfind('}')
                if start != -1 and end != -1 and end > start:
                    snippet = txt[start:end+1]
                    parsed = json.loads(snippet)

            if not parsed or 'is_cancer_related' not in parsed:
                return {
                    'is_cancer_related': False,
                    'confidence': 0.0,
                    'reason': 'Unparseable screening response'
                }

            is_related = bool(parsed.get('is_cancer_related', False))
            conf = float(parsed.get('confidence', 0.0))
            reason = str(parsed.get('reason', ''))
            return {
                'is_cancer_related': is_related,
                'confidence': conf,
                'reason': reason
            }

        except Exception as e:
            return {
                'is_cancer_related': False,
                'confidence': 0.0,
                'reason': f'Cancer-relevance screening error: {str(e)}'
            }

    def analyze_skin_lesion(self, image_bytes: bytes, prediction_result=None) -> dict:
        if not self.client:
            return {
                'success': False,
                'analysis': None,
                'error': 'Gemini API not configured'
            }
        try:
            if prediction_result:
                prompt = (
                    "Analyze this skin lesion image. A CNN model predicted: "
                    f"{prediction_result['predicted_class']} with "
                    f"{prediction_result['confidence']:.2%} confidence.\n\n"
                    "Provide:\n"
                    "1) A concise description of observed features\n"
                    "2) Key visual characteristics\n"
                    "3) Whether the AI prediction seems reasonable based on visible cues\n"
                    "4) A clear medical disclaimer to consult a clinician for diagnosis\n"
                    "5) General advice on skin health monitoring (ABCDE, high level)\n"
                    "Educational tone only; do NOT provide diagnosis."
                )
            else:
                prompt = (
                    "Analyze this skin lesion image.\n"
                    "Provide:\n"
                    "1) Concise description of observed features\n"
                    "2) Key visual characteristics\n"
                    "3) General information on common lesion types\n"
                    "4) Medical disclaimer to consult a clinician\n"
                    "5) General advice (ABCDE, high level)\n"
                    "Educational tone only; do NOT provide diagnosis."
                )

            response = self.client.models.generate_content(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg'),
                    prompt
                ]
            )

            return {
                'success': True,
                'analysis': self._safe_text(response),
                'error': None
            }

        except Exception as e:
            return {
                'success': False,
                'analysis': None,
                'error': str(e)
            }
