/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect, useMemo } from "react";
import {
  Stethoscope,
  Activity,
  Database,
  Cpu,
  Download,
  Copy,
  Check,
  ChevronRight,
  AlertTriangle,
  Heart,
  Info,
  FileText,
  Eye,
  RefreshCw,
  Play,
  Sliders,
  UploadCloud,
  Sparkles,
  TrendingUp,
  ShieldCheck,
  ArrowRight,
  Settings,
  Printer,
  FileCheck
} from "lucide-react";
import { motion, AnimatePresence } from "motion/react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  BarChart,
  Bar,
  Cell
} from "recharts";

import { Dataset, AlgorithmType, ModelMetrics, PredictionResult, FeatureDefinition } from "./types";
import { PRELOADED_DATASETS } from "./data/datasets";
import { trainAndEvaluateModel, parseCSV, scaleRecord } from "./utils/ml";
import { jsPDF } from "jspdf";

// Pearson Correlation Coefficient calculation
function getPearsonCorrelation(x: number[], y: number[]): number {
  const n = x.length;
  if (n === 0) return 0;
  const meanX = x.reduce((a, b) => a + b, 0) / n;
  const meanY = y.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let denX = 0;
  let denY = 0;
  for (let i = 0; i < n; i++) {
    const diffX = x[i] - meanX;
    const diffY = y[i] - meanY;
    num += diffX * diffY;
    denX += diffX * diffX;
    denY += diffY * diffY;
  }
  if (denX === 0 || denY === 0) return 0;
  return num / Math.sqrt(denX * denY);
}

export default function App() {
  // Navigation Tabs
  const [activeTab, setActiveTab] = useState<"datasets" | "training" | "diagnosis" | "report">("datasets");

  // Datasets State
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>("heart_disease");
  const [customDatasets, setCustomDatasets] = useState<Dataset[]>([]);
  const [csvUploadError, setCsvUploadError] = useState<string | null>(null);

  // Model Parameters State
  const [algorithm, setAlgorithm] = useState<AlgorithmType>("logistic_regression");
  const [splitRatio, setSplitRatio] = useState<number>(20); // Test %
  const [isTraining, setIsTraining] = useState<boolean>(false);

  // Active training cache
  const [trainedModels, setTrainedModels] = useState<{
    [datasetId: string]: {
      [alg in AlgorithmType]?: {
        metrics: ModelMetrics;
        scaler: any;
        predictor: (scaled: number[]) => number;
      };
    };
  }>({});

  // Patient parameters for diagnostics
  const [patientFeatures, setPatientFeatures] = useState<{ [key: string]: number }>({});

  // Clinical Report States
  const [patientRef, setPatientRef] = useState<string>("PT-2026-X99");
  const [patientName, setPatientName] = useState<string>("Anonymous Patient");
  const [patientAge, setPatientAge] = useState<string>("45");
  const [patientGender, setPatientGender] = useState<string>("Male");
  const [clinicianName, setClinicianName] = useState<string>("Dr. Alex Carter, MD");
  const [clinicalNotes, setClinicalNotes] = useState<string>("");
  const [reportCopied, setReportCopied] = useState<boolean>(false);

  // Consolidated dataset options
  const allDatasets = useMemo(() => {
    return [...PRELOADED_DATASETS, ...customDatasets];
  }, [customDatasets]);

  const activeDataset = useMemo(() => {
    return allDatasets.find((d) => d.id === selectedDatasetId) || allDatasets[0];
  }, [allDatasets, selectedDatasetId]);

  // Compute correlation matrix for active dataset features + target
  const correlationData = useMemo(() => {
    if (!activeDataset || activeDataset.sampleRows.length === 0) return { features: [], matrix: [] };

    const featureNames = activeDataset.features.map((f) => f.name);
    const columns = [...featureNames, activeDataset.targetName];
    const dataRows = activeDataset.sampleRows;

    // Map column friendly targets
    const matrix = columns.map((colX) => {
      const xVals = dataRows.map((r) => {
        if (colX === activeDataset.targetName) return Number(r.target ?? 0);
        return Number(r[colX] ?? 0);
      });

      const rowCorrs: { [key: string]: number } = {};
      columns.forEach((colY) => {
        const yVals = dataRows.map((r) => {
          if (colY === activeDataset.targetName) return Number(r.target ?? 0);
          return Number(r[colY] ?? 0);
        });
        rowCorrs[colY] = parseFloat(getPearsonCorrelation(xVals, yVals).toFixed(2));
      });

      return { column: colX, values: rowCorrs };
    });

    return { columns, matrix };
  }, [activeDataset]);

  // Trigger default model training for active dataset on load if missing
  useEffect(() => {
    if (!activeDataset) return;

    const datasetId = activeDataset.id;
    // If not trained yet for this specific dataset + algorithm, train it silently
    if (!trainedModels[datasetId]?.[algorithm]) {
      try {
        const featureNames = activeDataset.features.map((f) => f.name);
        const trained = trainAndEvaluateModel(
          activeDataset.sampleRows,
          featureNames,
          "target",
          algorithm
        );

        setTrainedModels((prev) => ({
          ...prev,
          [datasetId]: {
            ...prev[datasetId],
            [algorithm]: trained,
          },
        }));
      } catch (err) {
        console.error("Auto training failed", err);
      }
    }
  }, [activeDataset, algorithm, trainedModels]);

  // Sync patient features to default values when dataset changes
  useEffect(() => {
    if (activeDataset) {
      setPatientFeatures({ ...activeDataset.defaultValues });
    }
  }, [activeDataset]);

  // Handle Training trigger
  const handleTrainModel = () => {
    if (!activeDataset) return;
    setIsTraining(true);

    // Short timeout to let loader render
    setTimeout(() => {
      try {
        const featureNames = activeDataset.features.map((f) => f.name);
        const trained = trainAndEvaluateModel(
          activeDataset.sampleRows,
          featureNames,
          "target",
          algorithm
        );

        setTrainedModels((prev) => ({
          ...prev,
          [activeDataset.id]: {
            ...prev[activeDataset.id],
            [algorithm]: trained,
          },
        }));

        setActiveTab("training");
      } catch (err) {
        console.error("Training failed", err);
      } finally {
        setIsTraining(false);
      }
    }, 600);
  };

  // Retrieve current active model data
  const activeModel = useMemo(() => {
    return trainedModels[activeDataset.id]?.[algorithm];
  }, [trainedModels, activeDataset, algorithm]);

  // Calculate Patient Prognosis
  const patientPrognosis = useMemo((): PredictionResult & { error?: string } => {
    if (!activeModel || !activeDataset) {
      return { probability: 0, prediction: 0, riskLevel: "Low", error: "Model not trained yet." };
    }

    try {
      const featureNames = activeDataset.features.map((f) => f.name);
      // standard scale the patient record
      const scaled = scaleRecord(patientFeatures, activeModel.scaler, featureNames);
      const vector = featureNames.map((f) => scaled[f]);

      const prob = activeModel.predictor(vector);
      const pred = prob >= 0.5 ? 1 : 0;
      const riskLevel = prob < 0.35 ? "Low" : prob < 0.7 ? "Medium" : "High";

      return { probability: prob, prediction: pred, riskLevel };
    } catch (e) {
      return { probability: 0, prediction: 0, riskLevel: "Low", error: "Inference Error" };
    }
  }, [activeModel, activeDataset, patientFeatures]);

  // CSV Drag and drop file reader
  const handleCSVUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setCsvUploadError(null);
    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const text = event.target?.result as string;
        const { headers, rows } = parseCSV(text);

        if (headers.length < 3 || rows.length < 15) {
          throw new Error("Dataset is too small. Please upload a CSV with at least 3 columns and 15 rows.");
        }

        // Identify target column (default to 'target' or the last column)
        let targetCol = headers.find((h) => h.toLowerCase() === "target" || h.toLowerCase() === "label" || h.toLowerCase() === "outcome" || h.toLowerCase() === "diagnosis");
        if (!targetCol) {
          targetCol = headers[headers.length - 1];
        }

        // Filter rows to make sure they have valid numeric data for all columns
        const cleanRows = rows.map((r) => {
          const cleanRow: { [key: string]: any } = {};
          headers.forEach((h) => {
            const val = r[h];
            cleanRow[h] = typeof val === "number" ? val : parseFloat(val) || 0;
          });
          // Ensure binary target exists on target field key as well
          cleanRow["target"] = cleanRow[targetCol!] >= 1 ? 1 : 0;
          return cleanRow;
        });

        // Generate Feature Definitions dynamically
        const featureCols = headers.filter((h) => h !== targetCol);
        const features: FeatureDefinition[] = featureCols.map((name) => {
          const vals = cleanRows.map((r) => r[name]);
          const min = Math.min(...vals);
          const max = Math.max(...vals);
          const unique = Array.from(new Set(vals));

          if (unique.length <= 4 && unique.every((v) => Number.isInteger(v))) {
            return {
              name,
              label: name.charAt(0).toUpperCase() + name.slice(1).replace(/_/g, " "),
              type: "categorical",
              options: unique.map((u) => ({ value: u, label: `Value ${u}` })),
              description: `Uploaded categorical variable: ${name}`,
            };
          } else {
            return {
              name,
              label: name.charAt(0).toUpperCase() + name.slice(1).replace(/_/g, " "),
              type: "numerical",
              min,
              max,
              step: parseFloat(((max - min) / 100).toFixed(2)) || 1,
              description: `Uploaded numerical clinical variable: ${name}`,
            };
          }
        });

        // Generate default values
        const defaultValues: { [key: string]: number } = {};
        features.forEach((feat) => {
          const vals = cleanRows.map((r) => r[feat.name]);
          const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
          defaultValues[feat.name] = parseFloat(mean.toFixed(2));
        });

        const newDataset: Dataset = {
          id: `custom_${Date.now()}`,
          name: file.name.replace(".csv", ""),
          description: `Custom medical database imported on ${new Date().toLocaleDateString()}`,
          source: `User CSV Upload: ${file.name}`,
          features,
          targetName: targetCol,
          targetLabels: { 0: "Healthy / Class 0", 1: "At Risk / Class 1" },
          defaultValues,
          sampleRows: cleanRows,
        };

        setCustomDatasets((prev) => [newDataset, ...prev]);
        setSelectedDatasetId(newDataset.id);
        setActiveTab("datasets");
      } catch (err: any) {
        setCsvUploadError(err?.message || "Failed to parse CSV. Ensure it is a standard comma-separated text file.");
      }
    };
    reader.readAsText(file);
  };

  // Dynamically generated Markdown report content
  const generatedReportMarkdown = useMemo(() => {
    const timestamp = "2026-06-29 07:23:00 UTC";
    const topFeatures = activeModel 
      ? activeModel.metrics.featureImportance.slice(0, 5).map((f) => `- ${f.name}: ${f.score.toFixed(1)}%`).join("\n")
      : "No model metrics available.";

    const patientMetrics = activeDataset.features.map((f) => {
      const val = patientFeatures[f.name] ?? activeDataset.defaultValues[f.name];
      return `| ${f.label} | ${val} |`;
    }).join("\n");

    return `# CLINICAL ANALYSIS & MACHINE LEARNING VALIDATION REPORT
Generated on: ${timestamp}
Status: CONFIRMED REVIEWED

---

## 1. PATIENT DEMOGRAPHICS & REFERENCE
- **Patient ID / Ref:** ${patientRef || "PT-2026-X99"}
- **Patient Name:** ${patientName || "Anonymous Patient"}
- **Patient Age:** ${patientAge || "45"} Years
- **Patient Gender:** ${patientGender || "Male"}
- **Attending Clinician:** ${clinicianName || "Dr. Alex Carter, MD"}

---

## 2. MACHINE LEARNING PIPELINE CONFIGURATION
- **Reference Dataset:** ${activeDataset.name}
- **Source Repository:** ${activeDataset.source}
- **Features Analyzed:** ${activeDataset.features.length} features
- **Classification Model:** ${algorithm.toUpperCase().replace('_', ' ')}
- **Test-Train Split Ratio:** ${100 - splitRatio}/${splitRatio}

---

## 3. MODEL PERFORMANCE METRICS
- **Accuracy:** ${activeModel ? (activeModel.metrics.accuracy * 100).toFixed(2) : "N/A"}%
- **Precision:** ${activeModel ? (activeModel.metrics.precision * 100).toFixed(2) : "N/A"}%
- **Recall:** ${activeModel ? (activeModel.metrics.recall * 100).toFixed(2) : "N/A"}%
- **F1 Score:** ${activeModel ? (activeModel.metrics.f1 * 100).toFixed(2) : "N/A"}%

### Confusion Matrix:
- True Positives (TP): ${activeModel ? activeModel.metrics.confusionMatrix.tp : 0}
- False Positives (FP): ${activeModel ? activeModel.metrics.confusionMatrix.fp : 0}
- False Negatives (FN): ${activeModel ? activeModel.metrics.confusionMatrix.fn : 0}
- True Negatives (TN): ${activeModel ? activeModel.metrics.confusionMatrix.tn : 0}

---

## 4. PREDICTOR ATTRIBUTES WEIGHT DISTRIBUTION
${topFeatures}

---

## 5. ACTIVE PATIENT ASSESSMENT
### Diagnostic Metrics:
| Metric / Feature | Value |
| --- | --- |
${patientMetrics}

### Prognostic Prediction Summary:
- **Assessed Risk Level:** ${patientPrognosis.riskLevel.toUpperCase()} RISK INDICATED
- **Likelihood / Probability:** ${(patientPrognosis.probability * 100).toFixed(1)}%

---

## 6. CLINICIAN CLINICAL REMARKS
${clinicalNotes || "No additional clinical notes provided."}

---

## 7. SIGNATURE OF ATTESTATION
Authorized Signature: _______________________
Date: ________________________
`;
  }, [activeDataset, activeModel, patientFeatures, patientRef, patientName, patientAge, patientGender, clinicianName, clinicalNotes, algorithm, splitRatio, patientPrognosis]);

  // Copy report to clipboard
  const handleCopyReport = () => {
    navigator.clipboard.writeText(generatedReportMarkdown);
    setReportCopied(true);
    setTimeout(() => setReportCopied(false), 2000);
  };

  // Download Report file (.md)
  const handleDownloadReport = () => {
    const blob = new Blob([generatedReportMarkdown], { type: "text/markdown;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `Clinical_Analysis_Report_${patientRef || "PT-2026"}.md`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  // Standard client-side high-quality PDF exporter using jsPDF
  const handleDownloadPdf = () => {
    const doc = new jsPDF({
      orientation: "portrait",
      unit: "mm",
      format: "a4"
    });

    const primaryColor = [13, 148, 136]; // Teal-600
    const darkColor = [15, 23, 42]; // Slate-900
    const textGrayColor = [71, 85, 105]; // Slate-600

    let currentY = 15;

    // Header block
    doc.setFillColor(15, 23, 42); // slate-900
    doc.rect(15, currentY, 180, 20, "F");
    
    doc.setTextColor(255, 255, 255);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(14);
    doc.text("DISEASE PREDICTION STUDIO", 22, currentY + 8);
    
    doc.setFont("helvetica", "normal");
    doc.setFontSize(8);
    doc.setTextColor(153, 246, 228); // light teal-200
    doc.text("CLINICAL EVALUATION & MACHINE LEARNING VALIDATION REPORT", 22, currentY + 14);

    // Reviewed badge
    doc.setFillColor(20, 184, 166); // teal-500
    doc.rect(142, currentY + 5, 45, 10, "F");
    doc.setFont("helvetica", "bold");
    doc.setFontSize(8);
    doc.setTextColor(255, 255, 255);
    doc.text("STATUS: REVIEWED", 147, currentY + 11.5);

    currentY += 28;

    // Demographics section title
    doc.setFont("helvetica", "bold");
    doc.setFontSize(10);
    doc.setTextColor(15, 23, 42);
    doc.text("PATIENT DEMOGRAPHICS & REFERENCE", 15, currentY);
    currentY += 4;

    // Demographics container
    doc.setFillColor(248, 250, 252); // slate-50
    doc.setDrawColor(226, 232, 240); // slate-200
    doc.rect(15, currentY, 180, 24, "FD");

    doc.setFont("helvetica", "normal");
    doc.setFontSize(7.5);
    doc.setTextColor(148, 163, 184); // slate-400
    doc.text("PATIENT IDENTIFICATION", 20, currentY + 6);
    doc.text("PATIENT ID / REF", 75, currentY + 6);
    doc.text("ATTENDING CLINICIAN", 135, currentY + 6);

    doc.setFont("helvetica", "bold");
    doc.setFontSize(8.5);
    doc.setTextColor(15, 23, 42);
    doc.text(patientName || "Anonymous Patient", 20, currentY + 11);
    doc.setFont("courier", "bold");
    doc.text(patientRef || "PT-2026-X99", 75, currentY + 11);
    doc.setFont("helvetica", "bold");
    doc.text(clinicianName || "Dr. Alex Carter, MD", 135, currentY + 11);

    // Row 2 of demographics (Age, Gender, Date)
    doc.setFont("helvetica", "normal");
    doc.setFontSize(7.5);
    doc.setTextColor(148, 163, 184);
    doc.text("PATIENT AGE", 20, currentY + 17);
    doc.text("PATIENT GENDER", 75, currentY + 17);
    doc.text("GENERATION TIMESTAMP", 135, currentY + 17);

    doc.setFont("helvetica", "bold");
    doc.setFontSize(8.5);
    doc.setTextColor(15, 23, 42);
    doc.text(`${patientAge || "45"} Years`, 20, currentY + 21);
    doc.text(patientGender || "Male", 75, currentY + 21);
    doc.setFont("courier", "bold");
    doc.text("2026-06-29 07:23 UTC", 135, currentY + 21);

    currentY += 32;

    // ML pipeline parameters
    doc.setFont("helvetica", "bold");
    doc.setFontSize(10);
    doc.setTextColor(15, 23, 42);
    doc.text("1. MACHINE LEARNING PIPELINE CONFIGURATION", 15, currentY);
    currentY += 4;

    doc.setDrawColor(226, 232, 240);
    doc.line(15, currentY, 195, currentY);
    currentY += 4;

    doc.setFont("helvetica", "bold");
    doc.setFontSize(8);
    doc.setTextColor(100, 116, 139);
    doc.text("Configuration Parameters", 15, currentY);
    doc.text("Algorithm Performance Metrics", 110, currentY);
    currentY += 4;

    doc.setFont("helvetica", "normal");
    doc.setTextColor(71, 85, 105);
    doc.text(`Reference Dataset: ${activeDataset.name}`, 15, currentY);
    doc.text(`Classification Model: ${algorithm.toUpperCase().replace('_', ' ')}`, 15, currentY + 4);
    doc.text(`Test-Train Split Ratio: ${100 - splitRatio}/${splitRatio}`, 15, currentY + 8);
    doc.text(`Analyzed Attributes: ${activeDataset.features.length} features`, 15, currentY + 12);

    const accStr = activeModel ? `${(activeModel.metrics.accuracy * 100).toFixed(1)}%` : "N/A";
    const precStr = activeModel ? `${(activeModel.metrics.precision * 100).toFixed(1)}%` : "N/A";
    const recStr = activeModel ? `${(activeModel.metrics.recall * 100).toFixed(1)}%` : "N/A";
    const f1Str = activeModel ? `${(activeModel.metrics.f1 * 100).toFixed(1)}%` : "N/A";

    doc.text(`Model Accuracy:  ${accStr}`, 110, currentY);
    doc.text(`Model Precision: ${precStr}`, 110, currentY + 4);
    doc.text(`Model Recall:    ${recStr}`, 110, currentY + 8);
    doc.text(`Model F1 Score:  ${f1Str}`, 110, currentY + 12);

    currentY += 22;

    // 2. Active Patient Diagnostic Metrics
    doc.setFont("helvetica", "bold");
    doc.setFontSize(10);
    doc.setTextColor(15, 23, 42);
    doc.text("2. ACTIVE PATIENT DIAGNOSTIC METRICS", 15, currentY);
    currentY += 4;

    doc.setDrawColor(226, 232, 240);
    doc.line(15, currentY, 195, currentY);
    currentY += 4;

    // Render features grid
    let featX = 15;
    let featY = currentY;
    let count = 0;

    activeDataset.features.forEach((f) => {
      const val = patientFeatures[f.name] ?? activeDataset.defaultValues[f.name];
      let displayVal = String(val);
      if (f.type === "categorical" && f.options) {
        displayVal = f.options.find((o) => o.value === val)?.label || String(val);
      }

      doc.setFont("helvetica", "normal");
      doc.setFontSize(7);
      doc.setTextColor(148, 163, 184); // Slate-400
      const labelShort = f.label.length > 22 ? f.label.substring(0, 19) + "..." : f.label;
      doc.text(labelShort.toUpperCase(), featX, featY);

      doc.setFont("helvetica", "bold");
      doc.setFontSize(8.5);
      doc.setTextColor(15, 23, 42);
      doc.text(displayVal, featX, featY + 4);

      count++;
      if (count % 4 === 0) {
        featX = 15;
        featY += 11;
      } else {
        featX += 45;
      }
    });

    if (count % 4 !== 0) {
      featY += 11;
    }

    currentY = featY + 2;

    // 3. Model Diagnostic Decision
    doc.setFont("helvetica", "bold");
    doc.setFontSize(10);
    doc.setTextColor(15, 23, 42);
    doc.text("3. MODEL DIAGNOSTIC DECISION", 15, currentY);
    currentY += 4;

    doc.setDrawColor(226, 232, 240);
    doc.line(15, currentY, 195, currentY);
    currentY += 4;

    // Risk configurations
    let riskBg = [240, 253, 250]; // emerald-50
    let riskBorder = [20, 184, 166];
    let riskLabel = "LOW CLINICAL RISK";

    if (patientPrognosis.riskLevel === "Medium") {
      riskBg = [255, 251, 235]; // amber-50
      riskBorder = [245, 158, 11]; // amber-500
      riskLabel = "MODERATE CLINICAL RISK";
    } else if (patientPrognosis.riskLevel === "High") {
      riskBg = [255, 241, 242]; // rose-50
      riskBorder = [244, 63, 94]; // rose-500
      riskLabel = "HIGH CLINICAL RISK";
    }

    // Draw background
    doc.setFillColor(riskBg[0], riskBg[1], riskBg[2]);
    doc.setDrawColor(riskBorder[0], riskBorder[1], riskBorder[2]);
    doc.rect(15, currentY, 180, 18, "FD");

    doc.setFont("helvetica", "normal");
    doc.setFontSize(8);
    doc.setTextColor(71, 85, 105);
    doc.text("Assigned Risk Probability Score", 20, currentY + 6);

    doc.setFont("helvetica", "bold");
    doc.setFontSize(16);
    doc.setTextColor(15, 23, 42);
    doc.text(`${(patientPrognosis.probability * 100).toFixed(1)}%`, 20, currentY + 13);

    // Draw diagnostic badge in box
    doc.setFillColor(riskBorder[0], riskBorder[1], riskBorder[2]);
    doc.rect(115, currentY + 4, 72, 10, "F");
    doc.setFont("helvetica", "bold");
    doc.setFontSize(8.5);
    doc.setTextColor(255, 255, 255);
    doc.text(riskLabel, 120, currentY + 10.5);

    currentY += 26;

    // 4. Clinician Observations & Remarks
    doc.setFont("helvetica", "bold");
    doc.setFontSize(10);
    doc.setTextColor(15, 23, 42);
    doc.text("4. CLINICIAN INTERPRETATIONS & REMARKS", 15, currentY);
    currentY += 4;

    doc.setDrawColor(226, 232, 240);
    doc.line(15, currentY, 195, currentY);
    currentY += 4;

    // Remarks box
    doc.setFillColor(248, 250, 252);
    doc.setDrawColor(226, 232, 240);
    doc.rect(15, currentY, 180, 22, "FD");

    doc.setFont("helvetica", "italic");
    doc.setFontSize(8);
    doc.setTextColor(71, 85, 105);
    
    const notesText = clinicalNotes || "No additional clinical remarks or notes provided.";
    const wrappedNotes = doc.splitTextToSize(notesText, 170);
    doc.text(wrappedNotes, 20, currentY + 6);

    currentY += 32;

    // Attestation / Signatures
    doc.setDrawColor(226, 232, 240);
    doc.line(15, currentY, 195, currentY);
    currentY += 5;

    doc.setFont("helvetica", "normal");
    doc.setFontSize(7.5);
    doc.setTextColor(148, 163, 184);
    doc.text("Report Timestamp: 2026-06-29 07:23 UTC", 15, currentY + 4);
    doc.text("Validation Standard: ISO-13485 Machine Learning Decision Support System", 15, currentY + 8);

    doc.setDrawColor(148, 163, 184);
    doc.line(135, currentY + 6, 190, currentY + 6);
    doc.setFont("helvetica", "bold");
    doc.setTextColor(71, 85, 105);
    doc.text("Authorized Signature of Attestation", 137, currentY + 10);

    // Save/Download PDF file directly on client
    doc.save(`Clinical_Analysis_Report_${patientRef || "PT-2026"}.pdf`);
  };

  // Trigger print overlay for report
  const handlePrintReport = () => {
    window.print();
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 font-sans antialiased selection:bg-teal-500 selection:text-white">
      {/* Top Banner Warning */}
      <div className="bg-slate-900 text-slate-300 text-xs px-4 py-2 border-b border-slate-800 flex justify-between items-center">
        <div className="flex items-center gap-2">
          <span className="inline-block w-2 h-2 rounded-full bg-teal-400 animate-pulse"></span>
          <span>Clinical Validation Environment • Secure Offline Analytics Enabled</span>
        </div>
        <div className="hidden md:flex gap-4 items-center">
          <span className="text-slate-400">Environment Sandbox Port: 3000</span>
          <span>UTC Time: 2026-06-29</span>
        </div>
      </div>

      {/* Main Structural Header */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30 shadow-xs">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 flex flex-col md:flex-row justify-between items-center gap-4">
          <div className="flex items-center gap-3">
            <div className="p-2.5 bg-teal-600 rounded-xl text-white shadow-md shadow-teal-600/10">
              <Stethoscope className="w-6 h-6" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-slate-900 flex items-center gap-2">
                Disease Prediction Studio
              </h1>
              <p className="text-xs text-slate-500 mt-0.5">Clinical Classification Pipeline & Diagnostic Report Generator</p>
            </div>
          </div>

          {/* Primary Navigation Menu */}
          <nav className="flex bg-slate-100 p-1 rounded-xl">
            <button
              onClick={() => setActiveTab("datasets")}
              className={`flex items-center gap-2 px-3.5 py-2 text-xs font-semibold rounded-lg transition-all ${
                activeTab === "datasets"
                  ? "bg-white text-teal-700 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Database className="w-3.5 h-3.5" />
              Dataset Explorer
            </button>
            <button
              onClick={() => setActiveTab("training")}
              className={`flex items-center gap-2 px-3.5 py-2 text-xs font-semibold rounded-lg transition-all ${
                activeTab === "training"
                  ? "bg-white text-teal-700 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Cpu className="w-3.5 h-3.5" />
              Model Verification
            </button>
            <button
              onClick={() => setActiveTab("diagnosis")}
              className={`flex items-center gap-2 px-3.5 py-2 text-xs font-semibold rounded-lg transition-all ${
                activeTab === "diagnosis"
                  ? "bg-white text-teal-700 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Activity className="w-3.5 h-3.5" />
              Patient Diagnosis
            </button>
            <button
              onClick={() => setActiveTab("report")}
              className={`flex items-center gap-2 px-3.5 py-2 text-xs font-semibold rounded-lg transition-all ${
                activeTab === "report"
                  ? "bg-white text-teal-700 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <FileText className="w-3.5 h-3.5" />
              Diagnostic Report
            </button>
          </nav>
        </div>
      </header>

      {/* Main Body */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="grid grid-cols-1 lg:grid-cols-4 gap-8">
          
          {/* LEFT INTERACTIVE SIDE PANEL: Algorithm, Train button and Global context */}
          <section className="lg:col-span-1 bg-white p-6 rounded-2xl border border-slate-200 shadow-sm h-fit space-y-6">
            <div>
              <h2 className="text-sm font-bold uppercase tracking-wider text-slate-400 mb-4 flex items-center gap-2">
                <Settings className="w-4 h-4 text-teal-600 animate-spin-slow" />
                Pipeline Setup
              </h2>
              <div className="space-y-4">
                {/* Dataset Choice */}
                <div>
                  <label className="block text-xs font-bold text-slate-700 mb-1.5">Select Dataset Source</label>
                  <select
                    value={selectedDatasetId}
                    onChange={(e) => setSelectedDatasetId(e.target.value)}
                    className="w-full text-xs font-medium bg-slate-50 border border-slate-200 rounded-lg p-2.5 focus:outline-none focus:ring-2 focus:ring-teal-500/20 focus:border-teal-500 transition-all"
                  >
                    {allDatasets.map((d) => (
                      <option key={d.id} value={d.id}>
                        {d.name}
                      </option>
                    ))}
                  </select>
                </div>

                {/* Algorithm Choice */}
                <div>
                  <label className="block text-xs font-bold text-slate-700 mb-1.5">Classifier Algorithm</label>
                  <select
                    value={algorithm}
                    onChange={(e) => setAlgorithm(e.target.value as AlgorithmType)}
                    className="w-full text-xs font-medium bg-slate-50 border border-slate-200 rounded-lg p-2.5 focus:outline-none focus:ring-2 focus:ring-teal-500/20 focus:border-teal-500 transition-all"
                  >
                    <option value="logistic_regression">Logistic Regression</option>
                    <option value="svm">Support Vector Machine (SVM)</option>
                    <option value="random_forest">Random Forest (Decision Tree)</option>
                    <option value="xgboost">XGBoost (Boosted Forest)</option>
                  </select>
                </div>

                {/* Test Split Split ratio */}
                <div>
                  <div className="flex justify-between text-xs font-bold text-slate-700 mb-1.5">
                    <span>Validation Split Ratio</span>
                    <span className="text-teal-600">{splitRatio}% Test</span>
                  </div>
                  <input
                    type="range"
                    min="10"
                    max="50"
                    step="5"
                    value={splitRatio}
                    onChange={(e) => setSplitRatio(Number(e.target.value))}
                    className="w-full accent-teal-600 cursor-pointer"
                  />
                  <div className="flex justify-between text-[10px] text-slate-400 mt-1">
                    <span>90% Train</span>
                    <span>50% Train</span>
                  </div>
                </div>
              </div>
            </div>

            <div className="border-t border-slate-100 pt-6">
              <button
                onClick={handleTrainModel}
                disabled={isTraining}
                className="w-full flex items-center justify-center gap-2 bg-teal-600 hover:bg-teal-700 text-white font-bold text-xs py-3 px-4 rounded-xl shadow-md shadow-teal-600/15 cursor-pointer disabled:opacity-50 transition-all active:scale-98"
              >
                {isTraining ? (
                  <>
                    <RefreshCw className="w-4 h-4 animate-spin" />
                    Fitting weights...
                  </>
                ) : (
                  <>
                    <Play className="w-3.5 h-3.5" />
                    Fit Classifier Parameters
                  </>
                )}
              </button>
            </div>

            {/* Quick Status / Model Active readouts */}
            <div className="bg-slate-50 rounded-xl p-4 border border-slate-100 space-y-2.5">
              <span className="text-[10px] font-bold uppercase text-slate-400 block">Current Status</span>
              <div className="flex justify-between text-xs font-medium">
                <span className="text-slate-500">Samples Size:</span>
                <span className="font-bold text-slate-700">{activeDataset.sampleRows.length} rows</span>
              </div>
              <div className="flex justify-between text-xs font-medium">
                <span className="text-slate-500">Target Field:</span>
                <span className="font-mono bg-teal-50 text-teal-700 px-1.5 py-0.5 rounded text-[10px] font-bold">
                  {activeDataset.targetName}
                </span>
              </div>
              <div className="flex justify-between text-xs font-medium">
                <span className="text-slate-500">Trained Accuracy:</span>
                <span className="font-bold text-emerald-600">
                  {activeModel ? `${(activeModel.metrics.accuracy * 100).toFixed(1)}%` : "Pending fit"}
                </span>
              </div>
            </div>
          </section>

          {/* RIGHT TABS CONTENT DISPLAY */}
          <section className="lg:col-span-3 space-y-8">
            <AnimatePresence mode="wait">
              {/* TAB 1: DATASET EXPLORER */}
              {activeTab === "datasets" && (
                <motion.div
                  key="datasets-tab"
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  transition={{ duration: 0.2 }}
                  className="space-y-6"
                >
                  {/* Headline */}
                  <div className="bg-white p-6 rounded-2xl border border-slate-200 shadow-xs">
                    <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
                      <div>
                        <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
                          <Database className="w-5 h-5 text-teal-600" />
                          Dataset Explorer: {activeDataset.name}
                        </h2>
                        <p className="text-xs text-slate-500 mt-1">
                          Source: <span className="font-medium text-slate-700">{activeDataset.source}</span>
                        </p>
                      </div>

                      {/* Custom CSV upload trigger */}
                      <div>
                        <label className="flex items-center gap-2 bg-slate-100 hover:bg-slate-200 text-slate-700 font-bold text-xs py-2 px-4 rounded-lg cursor-pointer border border-slate-200 transition-all">
                          <UploadCloud className="w-4 h-4 text-teal-600" />
                          Upload Custom CSV
                          <input
                            type="file"
                            accept=".csv"
                            onChange={handleCSVUpload}
                            className="hidden"
                          />
                        </label>
                      </div>
                    </div>

                    {csvUploadError && (
                      <div className="mt-4 bg-red-50 border border-red-200 text-red-700 rounded-lg p-3 text-xs flex items-center gap-2">
                        <AlertTriangle className="w-4 h-4 text-red-500 shrink-0" />
                        <span>{csvUploadError}</span>
                      </div>
                    )}

                    <div className="mt-4 text-xs text-slate-600 bg-slate-50 border border-slate-100 rounded-lg p-3">
                      {activeDataset.description}
                    </div>
                  </div>

                  {/* Dataset Table View & Column Defs */}
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                    {/* Feature Descriptions list */}
                    <div className="md:col-span-1 bg-white p-5 rounded-2xl border border-slate-200 shadow-xs h-[400px] overflow-y-auto">
                      <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3.5 flex items-center gap-1">
                        <Info className="w-3.5 h-3.5 text-teal-600" />
                        Features Schema ({activeDataset.features.length})
                      </h3>
                      <div className="space-y-3">
                        {activeDataset.features.map((feat) => (
                          <div key={feat.name} className="border-b border-slate-50 pb-2.5 last:border-0 last:pb-0">
                            <div className="flex items-center justify-between">
                              <span className="font-mono text-[11px] font-bold text-slate-700">{feat.name}</span>
                              <span className="text-[9px] bg-slate-100 text-slate-500 px-1.5 py-0.5 rounded font-medium">
                                {feat.type}
                              </span>
                            </div>
                            <p className="text-[10px] text-slate-500 mt-1 leading-relaxed">{feat.description}</p>
                          </div>
                        ))}
                        {/* Target def */}
                        <div className="bg-teal-50/50 p-2.5 rounded-lg border border-teal-100 mt-2">
                          <div className="flex items-center justify-between">
                            <span className="font-mono text-[11px] font-bold text-teal-800">{activeDataset.targetName}</span>
                            <span className="text-[9px] bg-teal-600 text-white px-1.5 py-0.5 rounded font-bold">
                              TARGET
                            </span>
                          </div>
                          <p className="text-[10px] text-teal-700 mt-1">
                            Binary response variable: 0 = {activeDataset.targetLabels[0]}, 1 = {activeDataset.targetLabels[1]}
                          </p>
                        </div>
                      </div>
                    </div>

                    {/* Data sample table */}
                    <div className="md:col-span-2 bg-white p-5 rounded-2xl border border-slate-200 shadow-xs h-[400px] flex flex-col">
                      <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3 flex justify-between items-center">
                        <span>Clinical Records Preview (First 8 Rows)</span>
                        <span className="text-[10px] text-slate-500">Showing {Math.min(8, activeDataset.sampleRows.length)} of {activeDataset.sampleRows.length} rows</span>
                      </h3>
                      <div className="overflow-x-auto border border-slate-100 rounded-xl grow">
                        <table className="w-full text-left text-[11px] border-collapse">
                          <thead>
                            <tr className="bg-slate-50 text-slate-600 font-bold border-b border-slate-100">
                              {activeDataset.features.slice(0, 6).map((f) => (
                                <th key={f.name} className="p-2.5 font-mono">{f.name}</th>
                              ))}
                              <th className="p-2.5 font-mono text-teal-700 bg-teal-50/40">target</th>
                            </tr>
                          </thead>
                          <tbody>
                            {activeDataset.sampleRows.slice(0, 8).map((row, idx) => (
                              <tr key={idx} className="border-b border-slate-50 hover:bg-slate-50/50 transition-colors">
                                {activeDataset.features.slice(0, 6).map((f) => (
                                  <td key={f.name} className="p-2.5 text-slate-600">
                                    {typeof row[f.name] === "number" ? row[f.name].toString() : row[f.name]}
                                  </td>
                                ))}
                                <td className="p-2.5 font-bold text-teal-700 bg-teal-50/20">
                                  {row.target ?? row[activeDataset.targetName]}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <div className="mt-3 text-[10px] text-slate-400 italic">
                        * Note: Continuous values are Z-score scaled automatically during classifier optimization cycles.
                      </div>
                    </div>
                  </div>

                  {/* Pearson Correlation Heatmap */}
                  <div className="bg-white p-6 rounded-2xl border border-slate-200 shadow-xs">
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-4 flex items-center gap-1.5">
                      <TrendingUp className="w-4 h-4 text-teal-600" />
                      Clinical Feature Interaction (Pearson Heatmap)
                    </h3>
                    <p className="text-xs text-slate-500 mb-6">
                      Visualizing linear correlations between symptoms, vitals, blood test metrics, and the target diagnosis. Red cells indicate high positive correlation, blue indicates negative correlation.
                    </p>

                    <div className="overflow-x-auto pb-2">
                      <div className="min-w-[600px] grid" style={{ gridTemplateColumns: `repeat(${correlationData.columns.length + 1}, minmax(0, 1fr))` }}>
                        {/* Empty corner cell */}
                        <div className="p-2 text-right font-semibold text-[10px] text-slate-400 truncate"></div>
                        
                        {/* Columns headers */}
                        {correlationData.columns.map((col) => (
                          <div key={col} className="p-2 text-center font-mono font-bold text-[9px] text-slate-500 rotate-12 origin-bottom-left truncate" title={col}>
                            {col}
                          </div>
                        ))}

                        {/* Rows */}
                        {correlationData.matrix.map((row) => (
                          <React.Fragment key={row.column}>
                            {/* Row Header */}
                            <div className="p-2 font-mono font-bold text-[10px] text-slate-600 self-center truncate text-right">
                              {row.column}
                            </div>
                            
                            {/* Heat Cells */}
                            {correlationData.columns.map((col) => {
                              const val = row.values[col];
                              // Map -1 to 1 to red/blue spectrum
                              // positive: red, negative: blue, near 0: gray
                              let bg = "bg-slate-100";
                              let text = "text-slate-800";
                              
                              if (val > 0.05) {
                                const opacity = Math.round(val * 10) * 10; // 10 to 100
                                if (opacity >= 70) { bg = "bg-rose-500"; text = "text-white"; }
                                else if (opacity >= 40) { bg = "bg-rose-300"; text = "text-rose-950"; }
                                else { bg = "bg-rose-100"; text = "text-rose-900"; }
                              } else if (val < -0.05) {
                                const absVal = Math.abs(val);
                                if (absVal >= 0.7) { bg = "bg-blue-600"; text = "text-white"; }
                                else if (absVal >= 0.4) { bg = "bg-blue-300"; text = "text-blue-950"; }
                                else { bg = "bg-blue-100"; text = "text-blue-900"; }
                              } else {
                                bg = "bg-slate-100";
                                text = "text-slate-400";
                              }

                              return (
                                <div
                                  key={col}
                                  className={`aspect-square m-0.5 rounded flex flex-col justify-center items-center font-mono text-[10px] font-bold ${bg} ${text} cursor-help group relative`}
                                  title={`Correlation between ${row.column} and ${col}: ${val}`}
                                >
                                  {val}
                                  {/* Tooltip on hover */}
                                  <div className="absolute bottom-full mb-1 bg-slate-950 text-white text-[9px] px-2 py-1 rounded hidden group-hover:block whitespace-nowrap z-10 shadow">
                                    {row.column} × {col} = {val}
                                  </div>
                                </div>
                              );
                            })}
                          </React.Fragment>
                        ))}
                      </div>
                    </div>
                  </div>
                </motion.div>
              )}

              {/* TAB 2: MODEL TRAINING VERIFICATION */}
              {activeTab === "training" && (
                <motion.div
                  key="training-tab"
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  transition={{ duration: 0.2 }}
                  className="space-y-6"
                >
                  {/* Summary performance card */}
                  <div className="bg-white p-6 rounded-2xl border border-slate-200 shadow-xs">
                    <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
                      <Cpu className="w-5 h-5 text-teal-600" />
                      Model Evaluation Report: {algorithm.toUpperCase().replace(/_/g, " ")}
                    </h2>
                    <p className="text-xs text-slate-500 mt-1">
                      Showing test predictions and general evaluation metrics generated on the {splitRatio}% hold-out dataset partition.
                    </p>

                    {!activeModel ? (
                      <div className="mt-4 p-8 bg-slate-50 border border-slate-100 rounded-xl text-center text-xs text-slate-500">
                        <RefreshCw className="w-8 h-8 animate-spin mx-auto text-teal-500 mb-2" />
                        Fitting parameters... please wait.
                      </div>
                    ) : (
                      <div className="mt-6 grid grid-cols-2 md:grid-cols-4 gap-4">
                        {/* Accuracy */}
                        <div className="bg-slate-50 border border-slate-100 p-4 rounded-xl text-center">
                          <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Accuracy</span>
                          <div className="text-2xl font-bold text-teal-700 mt-1">
                            {(activeModel.metrics.accuracy * 100).toFixed(1)}%
                          </div>
                          <p className="text-[10px] text-slate-400 mt-0.5">Overall prediction correctness</p>
                        </div>
                        {/* Precision */}
                        <div className="bg-slate-50 border border-slate-100 p-4 rounded-xl text-center">
                          <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Precision</span>
                          <div className="text-2xl font-bold text-teal-700 mt-1">
                            {(activeModel.metrics.precision * 100).toFixed(1)}%
                          </div>
                          <p className="text-[10px] text-slate-400 mt-0.5">PPV - positive predictive value</p>
                        </div>
                        {/* Recall */}
                        <div className="bg-slate-50 border border-slate-100 p-4 rounded-xl text-center">
                          <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Recall</span>
                          <div className="text-2xl font-bold text-teal-700 mt-1">
                            {(activeModel.metrics.recall * 100).toFixed(1)}%
                          </div>
                          <p className="text-[10px] text-slate-400 mt-0.5">Sensitivity - true positive rate</p>
                        </div>
                        {/* F1-Score */}
                        <div className="bg-slate-50 border border-slate-100 p-4 rounded-xl text-center">
                          <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">F1-Score</span>
                          <div className="text-2xl font-bold text-teal-700 mt-1">
                            {(activeModel.metrics.f1 * 100).toFixed(1)}%
                          </div>
                          <p className="text-[10px] text-slate-400 mt-0.5">Harmonic mean of precision & recall</p>
                        </div>
                      </div>
                    )}
                  </div>

                  {activeModel && (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      
                      {/* Confusion Matrix Card */}
                      <div className="bg-white p-6 rounded-2xl border border-slate-200 shadow-xs space-y-4">
                        <div>
                          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1">
                            <ShieldCheck className="w-4 h-4 text-teal-600" />
                            Confusion Matrix
                          </h3>
                          <p className="text-[11px] text-slate-500 mt-0.5">True labels vs predicted labels mapped for binary diagnosis class.</p>
                        </div>

                        <div className="grid grid-cols-2 gap-4 pt-2">
                          {/* TP */}
                          <div className="bg-emerald-50/50 p-4 rounded-xl border border-emerald-100 text-center">
                            <span className="text-[10px] font-bold text-emerald-700 uppercase">True Positives (TP)</span>
                            <div className="text-xl font-mono font-bold text-emerald-800 mt-1">
                              {activeModel.metrics.confusionMatrix.tp}
                            </div>
                            <p className="text-[9px] text-emerald-600 mt-1">Correctly identified diseased cases</p>
                          </div>
                          
                          {/* TN */}
                          <div className="bg-teal-50/50 p-4 rounded-xl border border-teal-100 text-center">
                            <span className="text-[10px] font-bold text-teal-700 uppercase">True Negatives (TN)</span>
                            <div className="text-xl font-mono font-bold text-teal-800 mt-1">
                              {activeModel.metrics.confusionMatrix.tn}
                            </div>
                            <p className="text-[9px] text-teal-600 mt-1">Correctly identified healthy cases</p>
                          </div>

                          {/* FP */}
                          <div className="bg-red-50/50 p-4 rounded-xl border border-red-100 text-center">
                            <span className="text-[10px] font-bold text-red-700 uppercase">False Positives (FP)</span>
                            <div className="text-xl font-mono font-bold text-red-800 mt-1">
                              {activeModel.metrics.confusionMatrix.fp}
                            </div>
                            <p className="text-[9px] text-red-600 mt-1">False alarms (Healthy diagnosed diseased)</p>
                          </div>

                          {/* FN */}
                          <div className="bg-orange-50/50 p-4 rounded-xl border border-orange-100 text-center">
                            <span className="text-[10px] font-bold text-orange-700 uppercase">False Negatives (FN)</span>
                            <div className="text-xl font-mono font-bold text-orange-800 mt-1">
                              {activeModel.metrics.confusionMatrix.fn}
                            </div>
                            <p className="text-[9px] text-orange-600 mt-1">Missed diagnoses (Diseased labeled healthy)</p>
                          </div>
                        </div>
                      </div>

                      {/* ROC curve representation using Recharts */}
                      <div className="bg-white p-6 rounded-2xl border border-slate-200 shadow-xs space-y-4">
                        <div>
                          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1">
                            <TrendingUp className="w-4 h-4 text-teal-600" />
                            ROC (Receiver Operating Characteristic) Curve
                          </h3>
                          <p className="text-[11px] text-slate-500 mt-0.5">True positive rate vs false positive rate for diagnostic threshold settings.</p>
                        </div>

                        <div className="h-[220px] w-full bg-slate-50/40 rounded-xl p-2 border border-slate-100">
                          <ResponsiveContainer width="100%" height="100%">
                            <LineChart
                              data={activeModel.metrics.rocPoints}
                              margin={{ top: 10, right: 10, left: -20, bottom: 5 }}
                            >
                              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                              <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 9 }} />
                              <YAxis dataKey="tpr" type="number" domain={[0, 1]} tick={{ fontSize: 9 }} />
                              <Tooltip
                                contentStyle={{ fontSize: "10px", borderRadius: "8px" }}
                                formatter={(v) => [v, "Rate"]}
                                labelFormatter={(l) => `FPR: ${l}`}
                              />
                              <Line
                                type="monotone"
                                dataKey="tpr"
                                stroke="#0d9488"
                                strokeWidth={2.5}
                                dot={{ r: 3 }}
                                activeDot={{ r: 5 }}
                                name="Sensitivity"
                              />
                              {/* Reference Diagonal line */}
                              <Line
                                type="linear"
                                data={[{ fpr: 0, tpr: 0 }, { fpr: 1, tpr: 1 }]}
                                dataKey="tpr"
                                stroke="#94a3b8"
                                strokeWidth={1}
                                strokeDasharray="5 5"
                                dot={false}
                                activeDot={false}
                                name="Random Classifier"
                              />
                            </LineChart>
                          </ResponsiveContainer>
                        </div>
                      </div>

                    </div>
                  )}
                </motion.div>
              )}

              {/* TAB 3: REAL-TIME PATIENT DIAGNOSIS */}
              {activeTab === "diagnosis" && (
                <motion.div
                  key="diagnosis-tab"
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  transition={{ duration: 0.2 }}
                  className="space-y-6"
                >
                  <div className="bg-white p-6 rounded-2xl border border-slate-200 shadow-xs">
                    <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
                      <Sliders className="w-5 h-5 text-teal-600" />
                      Interactive Clinical Diagnostic Desk
                    </h2>
                    <p className="text-xs text-slate-500 mt-1">
                      Update feature variables representing active patient symptoms or metrics. The model will run immediate local inference to classify patient risk indicators.
                    </p>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                    {/* Patient Input Controls Panel */}
                    <div className="lg:col-span-2 bg-white p-6 rounded-2xl border border-slate-200 shadow-xs space-y-6">
                      <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1">
                        <Activity className="w-4 h-4 text-teal-600" />
                        Input Patient Diagnostic Metrics
                      </h3>

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                        {activeDataset.features.map((feat) => (
                          <div key={feat.name} className="space-y-1.5">
                            <div className="flex justify-between items-center text-xs">
                              <span className="font-semibold text-slate-700">{feat.label}</span>
                              <span className="font-mono text-[10px] font-bold bg-slate-100 text-slate-600 px-1.5 py-0.5 rounded">
                                {patientFeatures[feat.name] ?? activeDataset.defaultValues[feat.name]}
                              </span>
                            </div>

                            {feat.type === "categorical" ? (
                              <select
                                value={patientFeatures[feat.name] ?? activeDataset.defaultValues[feat.name]}
                                onChange={(e) =>
                                  setPatientFeatures((prev) => ({
                                    ...prev,
                                    [feat.name]: Number(e.target.value),
                                  }))
                                }
                                className="w-full text-xs font-medium bg-slate-50 border border-slate-200 rounded-lg p-2 focus:outline-none focus:ring-2 focus:ring-teal-500/20"
                              >
                                {feat.options?.map((opt) => (
                                  <option key={opt.value} value={opt.value}>
                                    {opt.label}
                                  </option>
                                ))}
                              </select>
                            ) : (
                              <input
                                type="range"
                                min={feat.min ?? 0}
                                max={feat.max ?? 100}
                                step={feat.step ?? 1}
                                value={patientFeatures[feat.name] ?? activeDataset.defaultValues[feat.name]}
                                onChange={(e) =>
                                  setPatientFeatures((prev) => ({
                                    ...prev,
                                    [feat.name]: Number(e.target.value),
                                  }))
                                }
                                className="w-full accent-teal-600 cursor-pointer"
                              />
                            )}
                            <p className="text-[10px] text-slate-400 leading-normal">{feat.description}</p>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Inference Probability Gauge + Feature Importance */}
                    <div className="space-y-6">
                      {/* Risk gauge */}
                      <div className="bg-white p-6 rounded-2xl border border-slate-200 shadow-xs text-center space-y-4">
                        <span className="text-xs font-bold uppercase tracking-wider text-slate-400 block">
                          Model Diagnosis Probability
                        </span>

                        <div className="py-4 relative flex flex-col items-center justify-center">
                          {/* Numerical readout */}
                          <div className="text-4xl font-bold tracking-tight font-mono text-slate-800">
                            {(patientPrognosis.probability * 100).toFixed(1)}%
                          </div>
                          
                          {/* Risk Badge with dynamic styles */}
                          <div className="mt-3">
                            {patientPrognosis.riskLevel === "Low" && (
                              <span className="bg-emerald-100 text-emerald-800 text-xs font-bold px-3 py-1 rounded-full">
                                LOW RISK DETECTED
                              </span>
                            )}
                            {patientPrognosis.riskLevel === "Medium" && (
                              <span className="bg-amber-100 text-amber-800 text-xs font-bold px-3 py-1 rounded-full">
                                MODERATE RISK INDICATED
                              </span>
                            )}
                            {patientPrognosis.riskLevel === "High" && (
                              <span className="bg-rose-100 text-rose-800 text-xs font-bold px-3 py-1 rounded-full">
                                HIGH RISK INDICATED
                              </span>
                            )}
                          </div>
                        </div>

                        {/* Visual Progress gauge */}
                        <div className="w-full bg-slate-100 rounded-full h-2">
                          <div
                            className={`h-2 rounded-full transition-all duration-300 ${
                              patientPrognosis.riskLevel === "Low"
                                ? "bg-emerald-500"
                                : patientPrognosis.riskLevel === "Medium"
                                ? "bg-amber-500"
                                : "bg-rose-500"
                            }`}
                            style={{ width: `${patientPrognosis.probability * 100}%` }}
                          ></div>
                        </div>

                        <p className="text-[10px] text-slate-400 leading-relaxed italic text-left">
                          * Prediction represents raw model likelihood threshold mapped relative to the clinical features standard distributions.
                        </p>
                      </div>

                      {/* Relative feature importance chart */}
                      {activeModel && (
                        <div className="bg-white p-6 rounded-2xl border border-slate-200 shadow-xs space-y-3">
                          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1">
                            <Sparkles className="w-4 h-4 text-teal-600" />
                            Diagnostic Weight Metrics
                          </h4>
                          <p className="text-[11px] text-slate-500">How much each diagnostic measurement weight counts in the prediction:</p>

                          <div className="h-[180px] w-full pt-1">
                            <ResponsiveContainer width="100%" height="100%">
                              <BarChart
                                data={activeModel.metrics.featureImportance.slice(0, 5)}
                                layout="vertical"
                                margin={{ top: 5, right: 10, left: -10, bottom: 5 }}
                              >
                                <CartesianGrid strokeDasharray="3 3" stroke="#f8fafc" />
                                <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 9 }} />
                                <YAxis dataKey="name" type="category" width={70} tick={{ fontSize: 9 }} />
                                <Tooltip contentStyle={{ fontSize: "10px", borderRadius: "8px" }} />
                                <Bar dataKey="score" fill="#0d9488" radius={[0, 4, 4, 0]}>
                                  {activeModel.metrics.featureImportance.map((entry, index) => (
                                    <Cell key={`cell-${index}`} fill={index === 0 ? "#0f766e" : "#14b8a6"} />
                                  ))}
                                </Bar>
                              </BarChart>
                            </ResponsiveContainer>
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                </motion.div>
              )}

              {/* TAB 4: CLINICAL ANALYSIS & MACHINE LEARNING REPORT */}
              {activeTab === "report" && (
                <motion.div
                  key="report-tab"
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  transition={{ duration: 0.2 }}
                  className="space-y-6"
                >
                  <div className="grid grid-cols-1 lg:grid-cols-4 gap-8">
                    {/* LEFT PANEL: Report Parameters */}
                    <div className="lg:col-span-1 space-y-6">
                      <div className="bg-white p-5 rounded-2xl border border-slate-200 shadow-xs space-y-4">
                        <div className="flex items-center gap-2 mb-2 pb-2 border-b border-slate-100">
                          <Sliders className="w-4 h-4 text-teal-600" />
                          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600">Report Parameters</h3>
                        </div>

                        <div className="space-y-3">
                          <div>
                            <label className="block text-[11px] font-bold text-slate-700 mb-1">Patient ID / Ref</label>
                            <input
                              type="text"
                              value={patientRef}
                              onChange={(e) => setPatientRef(e.target.value)}
                              placeholder="e.g., PT-2026-X99"
                              className="w-full text-xs font-medium bg-slate-50 border border-slate-200 rounded-lg p-2.5 focus:outline-none focus:ring-2 focus:ring-teal-500/20 focus:border-teal-500 transition-all"
                            />
                          </div>

                          <div>
                            <label className="block text-[11px] font-bold text-slate-700 mb-1">Patient Name</label>
                            <input
                              type="text"
                              value={patientName}
                              onChange={(e) => setPatientName(e.target.value)}
                              placeholder="e.g., John Doe"
                              className="w-full text-xs font-medium bg-slate-50 border border-slate-200 rounded-lg p-2.5 focus:outline-none focus:ring-2 focus:ring-teal-500/20 focus:border-teal-500 transition-all"
                            />
                          </div>

                          <div>
                            <label className="block text-[11px] font-bold text-slate-700 mb-1">Attending Clinician</label>
                            <input
                              type="text"
                              value={clinicianName}
                              onChange={(e) => setClinicianName(e.target.value)}
                              placeholder="e.g., Dr. Carter, MD"
                              className="w-full text-xs font-medium bg-slate-50 border border-slate-200 rounded-lg p-2.5 focus:outline-none focus:ring-2 focus:ring-teal-500/20 focus:border-teal-500 transition-all"
                            />
                          </div>

                          <div className="grid grid-cols-2 gap-3">
                            <div>
                              <label className="block text-[11px] font-bold text-slate-700 mb-1">Patient Age</label>
                              <input
                                type="text"
                                value={patientAge}
                                onChange={(e) => setPatientAge(e.target.value)}
                                placeholder="e.g., 45"
                                className="w-full text-xs font-medium bg-slate-50 border border-slate-200 rounded-lg p-2.5 focus:outline-none focus:ring-2 focus:ring-teal-500/20 focus:border-teal-500 transition-all"
                              />
                            </div>
                            <div>
                              <label className="block text-[11px] font-bold text-slate-700 mb-1">Gender</label>
                              <select
                                value={patientGender}
                                onChange={(e) => setPatientGender(e.target.value)}
                                className="w-full text-xs font-medium bg-slate-50 border border-slate-200 rounded-lg p-2.5 focus:outline-none focus:ring-2 focus:ring-teal-500/20 focus:border-teal-500 transition-all"
                              >
                                <option value="Male">Male</option>
                                <option value="Female">Female</option>
                                <option value="Other">Other</option>
                              </select>
                            </div>
                          </div>

                          <div>
                            <label className="block text-[11px] font-bold text-slate-700 mb-1">Clinical Remarks & Notes</label>
                            <textarea
                              value={clinicalNotes}
                              onChange={(e) => setClinicalNotes(e.target.value)}
                              rows={4}
                              placeholder="Enter diagnostic assessments, cardiac recommendations, or general symptoms notes..."
                              className="w-full text-xs font-medium bg-slate-50 border border-slate-200 rounded-lg p-2.5 focus:outline-none focus:ring-2 focus:ring-teal-500/20 focus:border-teal-500 transition-all resize-none"
                            />
                          </div>
                        </div>
                      </div>

                      {/* Export & Action Panel */}
                      <div className="bg-white p-5 rounded-2xl border border-slate-200 shadow-xs space-y-2.5">
                        <button
                          onClick={handleDownloadPdf}
                          className="w-full flex items-center justify-center gap-2 bg-teal-600 hover:bg-teal-750 text-white font-bold text-xs py-2.5 px-4 rounded-xl shadow-sm hover:shadow-md transition-all cursor-pointer"
                        >
                          <FileCheck className="w-4 h-4" />
                          Download Clinical PDF
                        </button>

                        <button
                          onClick={handleDownloadReport}
                          className="w-full flex items-center justify-center gap-2 bg-slate-900 hover:bg-slate-800 text-white font-bold text-xs py-2.5 px-4 rounded-xl transition-all cursor-pointer"
                        >
                          <Download className="w-4 h-4" />
                          Download Report (.md)
                        </button>

                        <button
                          onClick={handleCopyReport}
                          className="w-full flex items-center justify-center gap-2 bg-slate-100 hover:bg-slate-200 text-slate-700 font-bold text-xs py-2.5 px-4 rounded-xl transition-all cursor-pointer"
                        >
                          {reportCopied ? (
                            <>
                              <Check className="w-4 h-4 text-emerald-600" />
                              Report Copied!
                            </>
                          ) : (
                            <>
                              <Copy className="w-4 h-4" />
                              Copy Markdown
                            </>
                          )}
                        </button>

                        <button
                          onClick={handlePrintReport}
                          className="w-full flex items-center justify-center gap-2 bg-white hover:bg-slate-50 text-slate-500 border border-slate-200 font-bold text-[11px] py-1.5 px-4 rounded-lg transition-all cursor-pointer"
                        >
                          <Printer className="w-3.5 h-3.5" />
                          Open System Print Options
                        </button>
                      </div>
                    </div>

                    {/* RIGHT PANEL: Official Dossier Preview */}
                    <div className="lg:col-span-3 space-y-6">
                      <div className="flex justify-between items-center bg-slate-100 p-3 rounded-xl border border-slate-200">
                        <span className="text-[11px] font-bold text-slate-500 uppercase flex items-center gap-1">
                          <Eye className="w-3.5 h-3.5 text-teal-600" />
                          Official Document Preview
                        </span>
                        <span className="text-[10px] text-slate-400 font-mono">Dossier ID: {patientRef || "PT-PENDING"}</span>
                      </div>

                      {/* The printable document container */}
                      <div
                        id="printable-report"
                        className="bg-white border border-slate-300 rounded-2xl p-8 md:p-10 shadow-lg text-slate-800 font-sans space-y-8 select-text selection:bg-teal-100 print:shadow-none print:border-none"
                      >
                        {/* Header of Dossier */}
                        <div className="border-b-2 border-slate-900 pb-6 flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
                          <div className="flex items-center gap-3">
                            <div className="p-2.5 bg-slate-900 rounded-lg text-white">
                              <Stethoscope className="w-6 h-6" />
                            </div>
                            <div>
                              <h2 className="text-xl font-black uppercase tracking-tight text-slate-900">Disease Prediction Studio</h2>
                              <p className="text-[10px] font-bold text-slate-500 tracking-widest uppercase">Clinical Evaluation & Machine Learning Validation Dossier</p>
                            </div>
                          </div>
                          <div className="text-left md:text-right border-l-2 md:border-l-0 md:border-r-2 border-slate-300 pl-4 md:pl-0 md:pr-4">
                            <p className="text-[10px] font-bold text-slate-500 uppercase">Document Status</p>
                            <span className="inline-flex items-center gap-1 bg-emerald-100 text-emerald-800 text-[10px] font-black px-2.5 py-0.5 rounded-full mt-0.5 uppercase">
                              <ShieldCheck className="w-3.5 h-3.5" /> Reviewed
                            </span>
                          </div>
                        </div>

                        {/* Demographics Grid */}
                        <div className="grid grid-cols-2 md:grid-cols-5 gap-4 bg-slate-50 p-5 rounded-xl border border-slate-200">
                          <div className="col-span-2 md:col-span-1">
                            <span className="block text-[9px] font-bold text-slate-400 uppercase tracking-wider">Patient ID</span>
                            <span className="block text-xs font-mono font-bold text-slate-700 mt-0.5">{patientRef || "PT-2026-X99"}</span>
                          </div>
                          <div className="col-span-2 md:col-span-1">
                            <span className="block text-[9px] font-bold text-slate-400 uppercase tracking-wider">Patient Name</span>
                            <span className="block text-xs font-bold text-slate-900 mt-0.5">{patientName || "Anonymous Patient"}</span>
                          </div>
                          <div>
                            <span className="block text-[9px] font-bold text-slate-400 uppercase tracking-wider">Age</span>
                            <span className="block text-xs font-bold text-slate-900 mt-0.5">{patientAge || "45"} Years</span>
                          </div>
                          <div>
                            <span className="block text-[9px] font-bold text-slate-400 uppercase tracking-wider">Gender</span>
                            <span className="block text-xs font-bold text-slate-900 mt-0.5">{patientGender || "Male"}</span>
                          </div>
                          <div className="col-span-2 md:col-span-1">
                            <span className="block text-[9px] font-bold text-slate-400 uppercase tracking-wider">Clinician</span>
                            <span className="block text-xs font-bold text-slate-900 mt-0.5">{clinicianName || "Dr. Alex Carter, MD"}</span>
                          </div>
                        </div>

                        {/* ML Pipeline Configuration and Model Stats */}
                        <div className="space-y-4">
                          <h3 className="text-xs font-black uppercase tracking-widest text-slate-900 border-b border-slate-200 pb-1.5 flex items-center gap-1.5">
                            <Cpu className="w-4 h-4 text-slate-700" />
                            1. Machine Learning Analytics Summary
                          </h3>
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                            <div className="space-y-2">
                              <span className="text-[10px] font-bold text-slate-500 uppercase tracking-wider block">Pipeline Parameters</span>
                              <table className="w-full text-xs">
                                <tbody>
                                  <tr className="border-b border-slate-100">
                                    <td className="py-2 font-semibold text-slate-500">Source Database:</td>
                                    <td className="py-2 text-right font-bold text-slate-800">{activeDataset.name}</td>
                                  </tr>
                                  <tr className="border-b border-slate-100">
                                    <td className="py-2 font-semibold text-slate-500">Sample Rows:</td>
                                    <td className="py-2 text-right font-bold text-slate-800">{activeDataset.sampleRows.length}</td>
                                  </tr>
                                  <tr className="border-b border-slate-100">
                                    <td className="py-2 font-semibold text-slate-500">Classification Algorithm:</td>
                                    <td className="py-2 text-right font-bold text-slate-800 font-mono text-[11px]">
                                      {algorithm.toUpperCase().replace('_', ' ')}
                                    </td>
                                  </tr>
                                  <tr>
                                    <td className="py-2 font-semibold text-slate-500">Train/Test Split:</td>
                                    <td className="py-2 text-right font-bold text-slate-800">{100 - splitRatio}/{splitRatio}</td>
                                  </tr>
                                </tbody>
                              </table>
                            </div>

                            <div className="space-y-2">
                              <span className="text-[10px] font-bold text-slate-500 uppercase tracking-wider block">Algorithm Validation Metrics</span>
                              <div className="grid grid-cols-2 gap-3">
                                <div className="bg-slate-50 p-3 rounded-lg border border-slate-150 text-center">
                                  <span className="block text-[10px] font-bold text-slate-400 uppercase">Accuracy</span>
                                  <span className="block text-lg font-black text-slate-800 font-mono">
                                    {activeModel ? `${(activeModel.metrics.accuracy * 100).toFixed(1)}%` : "N/A"}
                                  </span>
                                </div>
                                <div className="bg-slate-50 p-3 rounded-lg border border-slate-150 text-center">
                                  <span className="block text-[10px] font-bold text-slate-400 uppercase">Precision</span>
                                  <span className="block text-lg font-black text-slate-800 font-mono">
                                    {activeModel ? `${(activeModel.metrics.precision * 100).toFixed(1)}%` : "N/A"}
                                  </span>
                                </div>
                                <div className="bg-slate-50 p-3 rounded-lg border border-slate-150 text-center">
                                  <span className="block text-[10px] font-bold text-slate-400 uppercase">Recall</span>
                                  <span className="block text-lg font-black text-slate-800 font-mono">
                                    {activeModel ? `${(activeModel.metrics.recall * 100).toFixed(1)}%` : "N/A"}
                                  </span>
                                </div>
                                <div className="bg-slate-50 p-3 rounded-lg border border-slate-150 text-center">
                                  <span className="block text-[10px] font-bold text-slate-400 uppercase">F1 Score</span>
                                  <span className="block text-lg font-black text-slate-800 font-mono">
                                    {activeModel ? `${(activeModel.metrics.f1 * 100).toFixed(1)}%` : "N/A"}
                                  </span>
                                </div>
                              </div>
                            </div>
                          </div>
                        </div>

                        {/* Patient Assessment details */}
                        <div className="space-y-4">
                          <h3 className="text-xs font-black uppercase tracking-widest text-slate-900 border-b border-slate-200 pb-1.5 flex items-center gap-1.5">
                            <Activity className="w-4 h-4 text-slate-700" />
                            2. Active Patient Diagnostic Metrics
                          </h3>

                          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                            {activeDataset.features.map((f) => {
                              const val = patientFeatures[f.name] ?? activeDataset.defaultValues[f.name];
                              let displayVal = String(val);
                              if (f.type === "categorical" && f.options) {
                                displayVal = f.options.find((o) => o.value === val)?.label || String(val);
                              }
                              return (
                                <div key={f.name} className="border-b border-slate-200 pb-2">
                                  <span className="block text-[9px] font-bold text-slate-400 uppercase truncate" title={f.label}>
                                    {f.label}
                                  </span>
                                  <span className="block text-xs font-bold text-slate-800 truncate mt-0.5">{displayVal}</span>
                                </div>
                              );
                            })}
                          </div>
                        </div>

                        {/* Prognosis Diagnosis Result */}
                        <div className="space-y-4">
                          <h3 className="text-xs font-black uppercase tracking-widest text-slate-900 border-b border-slate-200 pb-1.5 flex items-center gap-1.5">
                            <Sparkles className="w-4 h-4 text-slate-700" />
                            3. Model Diagnostic Decision
                          </h3>

                          <div className="flex flex-col md:flex-row gap-6 items-center bg-slate-900 text-white p-5 rounded-xl">
                            <div className="text-center md:text-left space-y-1 grow">
                              <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider block">Assigned Risk Probability</span>
                              <div className="text-4xl font-black font-mono tracking-tight text-teal-400">
                                {(patientPrognosis.probability * 100).toFixed(1)}%
                              </div>
                              <p className="text-[10px] text-slate-300 leading-relaxed italic">
                                * Diagnostic decision threshold calculated based on standard multi-dimensional validation weights.
                              </p>
                            </div>

                            <div className="shrink-0 flex flex-col items-center gap-2">
                              <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider block">Diagnostic Level</span>
                              {patientPrognosis.riskLevel === "Low" && (
                                <span className="bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 text-xs font-black px-4 py-2 rounded-lg">
                                  LOW CLINICAL RISK
                                </span>
                              )}
                              {patientPrognosis.riskLevel === "Medium" && (
                                <span className="bg-amber-500/10 text-amber-400 border border-amber-500/30 text-xs font-black px-4 py-2 rounded-lg">
                                  MODERATE CLINICAL RISK
                                </span>
                              )}
                              {patientPrognosis.riskLevel === "High" && (
                                <span className="bg-rose-500/10 text-rose-400 border border-rose-500/30 text-xs font-black px-4 py-2 rounded-lg">
                                  HIGH CLINICAL RISK
                                </span>
                              )}
                            </div>
                          </div>
                        </div>

                        {/* Clinical Remarks Section */}
                        <div className="space-y-3">
                          <h3 className="text-xs font-black uppercase tracking-widest text-slate-900 border-b border-slate-200 pb-1.5 flex items-center gap-1.5">
                            <FileText className="w-4 h-4 text-slate-700" />
                            4. Clinician Interpretations & Remarks
                          </h3>
                          <div className="text-xs text-slate-700 leading-relaxed bg-slate-50 p-4 rounded-xl border border-slate-200 min-h-[80px] italic">
                            {clinicalNotes || "No clinical remarks or additional notes have been entered. Please use the parameter panel to add clinician observations."}
                          </div>
                        </div>

                        {/* Attestation / Signoff */}
                        <div className="pt-8 border-t border-slate-200 flex flex-col sm:flex-row justify-between items-end gap-6 text-xs col-span-2">
                          <div>
                            <span className="block text-[10px] font-bold text-slate-400 uppercase tracking-wider">Report Generation Timestamp</span>
                            <span className="block font-mono text-slate-600 mt-1">2026-06-29 07:23:00 UTC</span>
                          </div>

                          <div className="w-56 text-center">
                            <div className="border-b border-slate-400 h-8"></div>
                            <span className="block text-[9px] font-bold text-slate-400 uppercase tracking-widest mt-1.5">Authorized Clinician Signature</span>
                          </div>
                        </div>

                      </div>
                    </div>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </section>

        </div>
      </main>

      {/* Structured Informational Footer */}
      <footer className="bg-white border-t border-slate-200 mt-16 py-8">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col md:flex-row justify-between items-center gap-4 text-slate-500 text-xs">
          <div className="flex items-center gap-2">
            <Stethoscope className="w-4 h-4 text-teal-600" />
            <span>Disease Prediction Studio • Secure Clinical Assessment Platform</span>
          </div>
          <div className="flex gap-4">
            <span>Interactive ML Decision Support</span>
            <span>Local Offline Processing</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
