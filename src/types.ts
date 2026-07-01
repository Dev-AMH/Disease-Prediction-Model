/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

export interface Dataset {
  id: string;
  name: string;
  description: string;
  source: string;
  features: FeatureDefinition[];
  targetName: string;
  targetLabels: { [key: number]: string };
  defaultValues: { [key: string]: number };
  sampleRows: { [key: string]: any }[];
}

export interface FeatureDefinition {
  name: string;
  label: string;
  type: "numerical" | "categorical";
  min?: number;
  max?: number;
  step?: number;
  options?: { value: number; label: string }[];
  description: string;
}

export type AlgorithmType = "logistic_regression" | "random_forest" | "svm" | "xgboost";

export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  confusionMatrix: {
    tp: number; // True Positive
    fp: number; // False Positive
    fn: number; // False Negative
    tn: number; // True Negative
  };
  rocPoints: { fpr: number; tpr: number }[];
  featureImportance: { name: string; score: number }[];
}

export interface PredictionResult {
  probability: number; // 0 to 1
  prediction: number;  // 0 or 1
  riskLevel: "Low" | "Medium" | "High";
}

export interface PythonFile {
  name: string;
  language: string;
  content: string;
  description: string;
}
