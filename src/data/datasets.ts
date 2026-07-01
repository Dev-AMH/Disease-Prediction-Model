/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { Dataset } from "../types";

// Pre-loaded datasets configurations and metadata
export const PRELOADED_DATASETS: Dataset[] = [
  {
    id: "heart_disease",
    name: "Heart Disease (UCI)",
    description: "Predict clinical presence of cardiovascular disease using standard cardiology metrics and physical symptoms.",
    source: "UCI Machine Learning Repository - Heart Disease Dataset",
    targetName: "Heart Disease",
    targetLabels: { 0: "Healthy", 1: "Heart Disease Present" },
    defaultValues: {
      age: 54,
      sex: 1,
      cp: 1,
      trestbps: 130,
      chol: 240,
      fbs: 0,
      restecg: 1,
      thalach: 150,
      exang: 0,
      oldpeak: 1.0,
    },
    features: [
      { name: "age", label: "Age (years)", type: "numerical", min: 18, max: 100, step: 1, description: "Patient's age in years." },
      {
        name: "sex",
        label: "Gender",
        type: "categorical",
        options: [
          { value: 0, label: "Female" },
          { value: 1, label: "Male" },
        ],
        description: "Biological sex at birth.",
      },
      {
        name: "cp",
        label: "Chest Pain Type",
        type: "categorical",
        options: [
          { value: 0, label: "Typical Angina" },
          { value: 1, label: "Atypical Angina" },
          { value: 2, label: "Non-Anginal Pain" },
          { value: 3, label: "Asymptomatic" },
        ],
        description: "Type of chest pain reported by the patient.",
      },
      { name: "trestbps", label: "Resting BP (mm Hg)", type: "numerical", min: 80, max: 200, step: 1, description: "Resting blood pressure in mm Hg on admission to the hospital." },
      { name: "chol", label: "Serum Cholesterol (mg/dl)", type: "numerical", min: 100, max: 600, step: 1, description: "Serum cholesterol levels in mg/dl." },
      {
        name: "fbs",
        label: "Fasting Blood Sugar > 120 mg/dl",
        type: "categorical",
        options: [
          { value: 0, label: "No (<= 120 mg/dl)" },
          { value: 1, label: "Yes (> 120 mg/dl)" },
        ],
        description: "Fasting blood sugar level indicator.",
      },
      {
        name: "restecg",
        label: "Resting ECG Results",
        type: "categorical",
        options: [
          { value: 0, label: "Normal" },
          { value: 1, label: "ST-T Wave Abnormality" },
          { value: 2, label: "Left Ventricular Hypertrophy" },
        ],
        description: "Resting electrocardiographic results.",
      },
      { name: "thalach", label: "Max Heart Rate Achieved", type: "numerical", min: 60, max: 220, step: 1, description: "Maximum heart rate achieved during exercise stress testing." },
      {
        name: "exang",
        label: "Exercise-Induced Angina",
        type: "categorical",
        options: [
          { value: 0, label: "No" },
          { value: 1, label: "Yes" },
        ],
        description: "Angina (chest pain) induced during active exercise stress.",
      },
      { name: "oldpeak", label: "ST Depression (oldpeak)", type: "numerical", min: 0.0, max: 6.2, step: 0.1, description: "ST depression induced by exercise relative to rest." },
    ],
    sampleRows: [], // Will be populated below
  },
  {
    id: "diabetes",
    name: "Diabetes Risk (Pima Indians)",
    description: "Assess diabetes onset risk using clinical variables like glucose tolerance, BMI, insulin, and blood pressure.",
    source: "UCI / National Institute of Diabetes and Digestive and Kidney Diseases",
    targetName: "Diabetes",
    targetLabels: { 0: "Healthy (Non-Diabetic)", 1: "Diabetic" },
    defaultValues: {
      pregnancies: 2,
      glucose: 120,
      blood_pressure: 70,
      skin_thickness: 20,
      insulin: 80,
      bmi: 32.0,
      pedigree: 0.45,
      age: 33,
    },
    features: [
      { name: "pregnancies", label: "Pregnancies", type: "numerical", min: 0, max: 17, step: 1, description: "Number of times pregnant." },
      { name: "glucose", label: "Plasma Glucose Concentration", type: "numerical", min: 40, max: 200, step: 1, description: "Plasma glucose concentration in a 2-hour oral glucose tolerance test." },
      { name: "blood_pressure", label: "Diastolic BP (mm Hg)", type: "numerical", min: 40, max: 130, step: 1, description: "Diastolic blood pressure in mm Hg." },
      { name: "skin_thickness", label: "Triceps Skinfold (mm)", type: "numerical", min: 0, max: 99, step: 1, description: "Triceps skinfold thickness in mm." },
      { name: "insulin", label: "2-Hour Serum Insulin (mu U/ml)", type: "numerical", min: 0, max: 800, step: 1, description: "2-hour serum insulin level." },
      { name: "bmi", label: "BMI (kg/m²)", type: "numerical", min: 14.0, max: 60.0, step: 0.1, description: "Body Mass Index (weight in kg / height in m²)." },
      { name: "pedigree", label: "Diabetes Pedigree Function", type: "numerical", min: 0.08, max: 2.5, step: 0.01, description: "A score calculating hereditary risk based on relative's diabetic history." },
      { name: "age", label: "Age (years)", type: "numerical", min: 21, max: 90, step: 1, description: "Patient's age in years." },
    ],
    sampleRows: [], // Will be populated below
  },
  {
    id: "breast_cancer",
    name: "Breast Cancer Diagnostic",
    description: "Determine whether breast tumor biopsies are benign or malignant based on digitized nucleus characteristics.",
    source: "UCI Machine Learning Repository - Wisconsin Breast Cancer Dataset",
    targetName: "Tumor Diagnosis",
    targetLabels: { 0: "Benign", 1: "Malignant" },
    defaultValues: {
      radius_mean: 14.0,
      texture_mean: 19.0,
      perimeter_mean: 90.0,
      area_mean: 650.0,
      smoothness_mean: 0.1,
      compactness_mean: 0.1,
      concavity_mean: 0.08,
      symmetry_mean: 0.18,
    },
    features: [
      { name: "radius_mean", label: "Mean Radius", type: "numerical", min: 6.0, max: 30.0, step: 0.1, description: "Mean of distances from center to points on the perimeter." },
      { name: "texture_mean", label: "Mean Texture", type: "numerical", min: 9.0, max: 40.0, step: 0.1, description: "Standard deviation of gray-scale values in the tumor scan." },
      { name: "perimeter_mean", label: "Mean Perimeter", type: "numerical", min: 40.0, max: 190.0, step: 0.1, description: "Mean size of the tumor perimeter." },
      { name: "area_mean", label: "Mean Area", type: "numerical", min: 140.0, max: 2500.0, step: 1.0, description: "Mean surface area of the tumor nucleus." },
      { name: "smoothness_mean", label: "Mean Smoothness", type: "numerical", min: 0.05, max: 0.16, step: 0.01, description: "Mean of local variation in radius lengths." },
      { name: "compactness_mean", label: "Mean Compactness", type: "numerical", min: 0.02, max: 0.35, step: 0.01, description: "Perimeter² / area - 1.0 (mean values)." },
      { name: "concavity_mean", label: "Mean Concavity", type: "numerical", min: 0.0, max: 0.45, step: 0.01, description: "Severity of concave portions of the contour (mean values)." },
      { name: "symmetry_mean", label: "Mean Symmetry", type: "numerical", min: 0.1, max: 0.3, step: 0.01, description: "Symmetry measurement of the tumor boundary." },
    ],
    sampleRows: [], // Will be populated below
  },
];

// Generate synthetic but clinically coherent data rows to support real client-side training and plotting.
function generateHeartDiseaseData(): { [key: string]: any }[] {
  const rows: { [key: string]: any }[] = [];
  // Use a predictable seedable-like approach or simple random loops with target dependencies
  for (let i = 0; i < 200; i++) {
    const age = Math.floor(35 + Math.random() * 45);
    const sex = Math.random() > 0.3 ? 1 : 0; // more males in cardiology data typical
    const cp = Math.floor(Math.random() * 4);
    const trestbps = Math.floor(105 + Math.random() * 70);
    const chol = Math.floor(170 + Math.random() * 180);
    const fbs = Math.random() > 0.85 ? 1 : 0;
    const restecg = Math.random() > 0.5 ? 1 : Math.random() > 0.5 ? 2 : 0;
    const thalach = Math.floor(110 + (100 - age) * 0.8 + Math.random() * 40);
    const exang = Math.random() > 0.65 ? 1 : 0;
    const oldpeak = Math.max(0, parseFloat((Math.random() * 3.5 + (exang === 1 ? 1.0 : 0)).toFixed(1)));

    // Predict probability based on cardiological risk indicators
    let riskScore = -3.0;
    riskScore += (age - 50) * 0.04;
    riskScore += sex * 0.6;
    riskScore += (cp === 3 ? 1.5 : cp === 2 ? -0.5 : cp === 1 ? 0.2 : 0.8); // Asymptomatic cp often high risk in UCI, typical angina less
    riskScore += (trestbps - 120) * 0.015;
    riskScore += (chol - 220) * 0.005;
    riskScore += restecg * 0.3;
    riskScore += (150 - thalach) * 0.025;
    riskScore += exang * 1.2;
    riskScore += oldpeak * 0.8;

    const prob = 1 / (1 + Math.exp(-riskScore));
    const target = prob > 0.5 ? 1 : 0;

    rows.push({
      age,
      sex,
      cp,
      trestbps,
      chol,
      fbs,
      restecg,
      thalach,
      exang,
      oldpeak,
      target,
    });
  }
  return rows;
}

function generateDiabetesData(): { [key: string]: any }[] {
  const rows: { [key: string]: any }[] = [];
  for (let i = 0; i < 200; i++) {
    const age = Math.floor(21 + Math.random() * 55);
    const pregnancies = Math.floor(Math.random() * (age > 35 ? 8 : 4));
    const glucose = Math.floor(65 + Math.random() * 130);
    const blood_pressure = Math.floor(55 + Math.random() * 60);
    const skin_thickness = Math.floor(10 + Math.random() * 45);
    const insulin = Math.floor(15 + Math.random() * 300);
    const bmi = parseFloat((18.5 + Math.random() * 28.0).toFixed(1));
    const pedigree = parseFloat((0.1 + Math.random() * 1.6).toFixed(2));

    // Logistic model for risk
    let riskScore = -4.5;
    riskScore += pregnancies * 0.12;
    riskScore += (glucose - 100) * 0.04;
    riskScore += (blood_pressure - 75) * 0.005;
    riskScore += (bmi - 25) * 0.12;
    riskScore += pedigree * 1.5;
    riskScore += (age - 30) * 0.02;
    riskScore += insulin * 0.002;

    const prob = 1 / (1 + Math.exp(-riskScore));
    const target = prob > 0.45 ? 1 : 0;

    rows.push({
      pregnancies,
      glucose,
      blood_pressure,
      skin_thickness,
      insulin,
      bmi,
      pedigree,
      age,
      target,
    });
  }
  return rows;
}

function generateBreastCancerData(): { [key: string]: any }[] {
  const rows: { [key: string]: any }[] = [];
  for (let i = 0; i < 200; i++) {
    const radius_mean = parseFloat((8.0 + Math.random() * 16.0).toFixed(2));
    const texture_mean = parseFloat((10.0 + Math.random() * 25.0).toFixed(2));
    const perimeter_mean = parseFloat((radius_mean * 6.28 + Math.random() * 10 - 5).toFixed(1));
    const area_mean = parseFloat((3.14 * Math.pow(radius_mean, 2) + Math.random() * 100 - 50).toFixed(1));
    const smoothness_mean = parseFloat((0.06 + Math.random() * 0.08).toFixed(3));
    const compactness_mean = parseFloat((0.03 + Math.random() * 0.25).toFixed(3));
    const concavity_mean = parseFloat((Math.max(0, (radius_mean - 10) * 0.02 + Math.random() * 0.2)).toFixed(3));
    const symmetry_mean = parseFloat((0.12 + Math.random() * 0.15).toFixed(3));

    // malignant correlates with large, dense, irregular nuclei
    let riskScore = -6.5;
    riskScore += (radius_mean - 13.0) * 1.1;
    riskScore += (texture_mean - 18.0) * 0.15;
    riskScore += (compactness_mean - 0.1) * 6.0;
    riskScore += concavity_mean * 12.0;
    riskScore += (smoothness_mean - 0.1) * 10.0;
    riskScore += (area_mean - 550) * 0.003;

    const prob = 1 / (1 + Math.exp(-riskScore));
    const target = prob > 0.5 ? 1 : 0;

    rows.push({
      radius_mean,
      texture_mean,
      perimeter_mean,
      area_mean,
      smoothness_mean,
      compactness_mean,
      concavity_mean,
      symmetry_mean,
      target,
    });
  }
  return rows;
}

// Populate sampleRows dynamically
PRELOADED_DATASETS[0].sampleRows = generateHeartDiseaseData();
PRELOADED_DATASETS[1].sampleRows = generateDiabetesData();
PRELOADED_DATASETS[2].sampleRows = generateBreastCancerData();
