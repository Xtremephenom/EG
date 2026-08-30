export type BBox = [x: number, y: number, width: number, height: number];

export type VisionDetectionType =
  | "face"
  | "text"
  | "ui_element"
  | "sensitive_candidate";

export type DetectionSource =
  | "vision"
  | "ocr"
  | "fusion";

export interface OCRSpan {
  text: string;
  bbox: BBox;
}

export interface VisionDetection {
  type: VisionDetectionType;
  bbox: BBox;
  confidence: number;
  source: DetectionSource;

  // Present only when type === "text"
  text?: string;

  // Optional word-level OCR localization.
  // spans[].text must reconstruct text in reading order.
  spans?: OCRSpan[];
}

export type RedactionType =
  | "FACE"
  | "PASSWORD_FIELD"
  | "PERSON"
  | "EMAIL"
  | "PHONE"
  | "ADDRESS"
  | "ID"
  | "PAYMENT"
  | "OTHER";

export interface Redaction {
  type: RedactionType;
  bbox?: BBox;
  placeholder?: string;
  reason: string;
  confidence: number;
}