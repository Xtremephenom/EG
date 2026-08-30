# Vision ↔ Privacy Contract

Role 4 (Vision) produces `VisionDetection[]`.

Role 5 (Privacy) consumes `VisionDetection[]` and makes the
final sensitivity/redaction decision.

For `type: "text"`:
- `text` contains the OCR text.
- `spans` is optional.
- If `spans` exists, its text values reconstruct `text` in reading order.
- All bounding boxes use top-left origin and device-pixel coordinates.

Role 4 does not make final privacy/redaction decisions.

Role 5 does not redesign the vision model.

Shared interfaces must not be changed unilaterally.