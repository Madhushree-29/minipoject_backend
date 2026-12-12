from pathlib import Path
import ast

path = Path("ai/report_generator.py")
code = path.read_text(encoding="utf-8")

new_block = '''XAI_EXPLANATIONS = {

    "en": (
        "Grad-CAM highlights regions associated with "
        "the AI prediction. Retinal masking improves "
        "visualization only and does not change the "
        "AI prediction. The heatmap does not confirm "
        "actual disease lesion locations."
    ),

    "kn": (
        "Grad-CAM AI ಮುನ್ಸೂಚನೆಗೆ ಸಂಬಂಧಿಸಿದ "
        "ಚಿತ್ರದ ಪ್ರದೇಶಗಳನ್ನು ತೋರಿಸುತ್ತದೆ. "
        "ರೆಟಿನಾ ಮಾಸ್ಕಿಂಗ್ ದೃಶ್ಯೀಕರಣವನ್ನು ಮಾತ್ರ ಸುಧಾರಿಸುತ್ತದೆ. "
        "ಇದು AI ಮುನ್ಸೂಚನೆಯನ್ನು ಬದಲಾಯಿಸುವುದಿಲ್ಲ. "
        "ಹೀಟ್‌ಮ್ಯಾಪ್ ನಿಜವಾದ ರೋಗದ ಗಾಯಗಳ ಸ್ಥಳಗಳನ್ನು "
        "ದೃಢಪಡಿಸುವುದಿಲ್ಲ."
    ),

    "hi": (
        "Grad-CAM AI पूर्वानुमान से जुड़े "
        "छवि क्षेत्रों को दिखाता है। "
        "रेटिना मास्किंग केवल दृश्य प्रस्तुति को सुधारती है। "
        "यह AI पूर्वानुमान को नहीं बदलती। "
        "हीटमैप रोग के वास्तविक घावों के स्थानों "
        "की पुष्टि नहीं करता।"
    )
}'''

tree = ast.parse(code)

matches = [
    node for node in tree.body
    if isinstance(node, ast.Assign)
    and any(
        isinstance(target, ast.Name)
        and target.id == "XAI_EXPLANATIONS"
        for target in node.targets
    )
]

if len(matches) != 1:
    raise SystemExit(
        "Expected explanation block not found. "
        "No changes made."
    )

node = matches[0]

lines = code.splitlines(keepends=True)

updated_code = (
    "".join(lines[:node.lineno - 1])
    + new_block + "\n"
    + "".join(lines[node.end_lineno:])
)

compile(updated_code, str(path), "exec")

path.write_text(updated_code, encoding="utf-8")

print("=" * 60)
print("Grad-CAM explanations updated successfully.")
print("English, Kannada and Hindi updated.")
print("AI prediction logic unchanged.")
print("=" * 60)