/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { AlgorithmType, ModelMetrics, PredictionResult } from "../types";

// Standard Helper: Sigmoid function with stability guards
function sigmoid(x: number): number {
  const clipped = Math.max(-15, Math.min(15, x));
  return 1 / (1 + Math.exp(-clipped));
}

// Z-Score Standardizer
interface Scaler {
  means: { [key: string]: number };
  stds: { [key: string]: number };
}

export function buildScaler(data: { [key: string]: any }[], featureNames: string[]): Scaler {
  const means: { [key: string]: number } = {};
  const stds: { [key: string]: number } = {};

  for (const feat of featureNames) {
    const values = data.map((d) => Number(d[feat] ?? 0));
    const mean = values.reduce((sum, v) => sum + v, 0) / (values.length || 1);
    const variance = values.reduce((sum, v) => sum + Math.pow(v - mean, 2), 0) / (values.length || 1);
    const std = Math.sqrt(variance) || 1e-5; // avoid division by zero

    means[feat] = mean;
    stds[feat] = std;
  }

  return { means, stds };
}

export function scaleRecord(record: { [key: string]: any }, scaler: Scaler, featureNames: string[]): { [key: string]: number } {
  const scaled: { [key: string]: number } = {};
  for (const feat of featureNames) {
    const val = Number(record[feat] ?? 0);
    scaled[feat] = (val - scaler.means[feat]) / scaler.stds[feat];
  }
  return scaled;
}

// --- LOGISTIC REGRESSION ---
class LogisticRegression {
  weights: number[] = [];
  bias: number = 0;

  fit(X: number[][], y: number[], lr = 0.05, epochs = 150) {
    const numFeatures = X[0]?.length || 0;
    this.weights = new Array(numFeatures).fill(0);
    this.bias = 0;

    for (let epoch = 0; epoch < epochs; epoch++) {
      for (let i = 0; i < X.length; i++) {
        const xi = X[i];
        const yi = y[i];

        // Linear prediction
        let linear = this.bias;
        for (let j = 0; j < numFeatures; j++) {
          linear += xi[j] * this.weights[j];
        }

        const pred = sigmoid(linear);
        const error = pred - yi;

        // Gradient Descent update
        for (let j = 0; j < numFeatures; j++) {
          this.weights[j] -= lr * error * xi[j] + 0.01 * this.weights[j]; // standard L2 regularization
        }
        this.bias -= lr * error;
      }
    }
  }

  predictProb(x: number[]): number {
    let linear = this.bias;
    for (let j = 0; j < x.length; j++) {
      linear += x[j] * this.weights[j];
    }
    return sigmoid(linear);
  }
}

// --- SUPPORT VECTOR MACHINE (SVM) ---
class LinearSVM {
  weights: number[] = [];
  bias: number = 0;

  fit(X: number[][], y: number[], lr = 0.02, epochs = 150, lambda = 0.01) {
    const numFeatures = X[0]?.length || 0;
    this.weights = new Array(numFeatures).fill(0);
    this.bias = 0;

    // Convert labels from 0/1 to -1/+1 for classical hinge-loss SVM
    const ySvm = y.map((label) => (label === 1 ? 1 : -1));

    for (let epoch = 0; epoch < epochs; epoch++) {
      for (let i = 0; i < X.length; i++) {
        const xi = X[i];
        const yi = ySvm[i];

        let dot = this.bias;
        for (let j = 0; j < numFeatures; j++) {
          dot += xi[j] * this.weights[j];
        }

        // Hinge loss gradient step
        const condition = yi * dot >= 1;
        for (let j = 0; j < numFeatures; j++) {
          if (condition) {
            this.weights[j] -= lr * (2 * lambda * this.weights[j]);
          } else {
            this.weights[j] -= lr * (2 * lambda * this.weights[j] - yi * xi[j]);
            this.bias += lr * yi;
          }
        }
      }
    }
  }

  predictProb(x: number[]): number {
    let dot = this.bias;
    for (let j = 0; j < x.length; j++) {
      dot += x[j] * this.weights[j];
    }
    // Platt scaling approximation to convert SVM margin distance to probability
    return sigmoid(dot * 1.5);
  }
}

// --- DECISION TREE / RANDOM FOREST NODE ---
interface TreeNode {
  isLeaf: boolean;
  featureIndex?: number;
  splitValue?: number;
  left?: TreeNode;
  right?: TreeNode;
  prediction?: number;
  impurityDecrease?: number;
}

class DecisionTree {
  root: TreeNode | null = null;
  maxDepth: number = 4;
  featureImportance: number[] = [];

  fit(X: number[][], y: number[]) {
    const numFeatures = X[0]?.length || 0;
    this.featureImportance = new Array(numFeatures).fill(0);
    this.root = this.buildTree(X, y, 0, numFeatures);
  }

  private calculateGini(labels: number[]): number {
    if (labels.length === 0) return 0;
    const count1 = labels.reduce((sum, l) => sum + l, 0);
    const p1 = count1 / labels.length;
    const p0 = 1 - p1;
    return 1 - (p1 * p1 + p0 * p0);
  }

  private buildTree(X: number[][], y: number[], depth: number, numFeatures: number): TreeNode {
    const numSamples = X.length;

    // Check stop criteria
    const allSame = y.every((val) => val === y[0]);
    if (depth >= this.maxDepth || numSamples <= 5 || allSame) {
      const positiveCount = y.reduce((sum, val) => sum + val, 0);
      const leafValue = numSamples > 0 ? (positiveCount / numSamples >= 0.5 ? 1 : 0) : 0;
      return { isLeaf: true, prediction: leafValue };
    }

    let bestGiniDecrease = -1;
    let bestFeature = -1;
    let bestSplitValue = 0;
    let bestLeftIdxs: number[] = [];
    let bestRightIdxs: number[] = [];

    const parentGini = this.calculateGini(y);

    // Scan all features and potential split points
    for (let f = 0; f < numFeatures; f++) {
      // Get unique sorted values of feature
      const featureValues = X.map((row) => row[f]);
      const uniqueVals = Array.from(new Set(featureValues)).sort((a, b) => a - b);

      // Evaluate midpoint splits
      for (let s = 0; s < uniqueVals.length - 1; s++) {
        const splitVal = (uniqueVals[s] + uniqueVals[s + 1]) / 2;
        const leftIdxs: number[] = [];
        const rightIdxs: number[] = [];

        for (let i = 0; i < numSamples; i++) {
          if (X[i][f] <= splitVal) leftIdxs.push(i);
          else rightIdxs.push(i);
        }

        if (leftIdxs.length === 0 || rightIdxs.length === 0) continue;

        const leftY = leftIdxs.map((idx) => y[idx]);
        const rightY = rightIdxs.map((idx) => y[idx]);

        const leftGini = this.calculateGini(leftY);
        const rightGini = this.calculateGini(rightY);

        const childGini = (leftY.length / numSamples) * leftGini + (rightY.length / numSamples) * rightGini;
        const giniDecrease = parentGini - childGini;

        if (giniDecrease > bestGiniDecrease) {
          bestGiniDecrease = giniDecrease;
          bestFeature = f;
          bestSplitValue = splitVal;
          bestLeftIdxs = leftIdxs;
          bestRightIdxs = rightIdxs;
        }
      }
    }

    // If no useful split found, make leaf
    if (bestFeature === -1 || bestGiniDecrease <= 1e-4) {
      const positiveCount = y.reduce((sum, val) => sum + val, 0);
      const leafValue = numSamples > 0 ? (positiveCount / numSamples >= 0.5 ? 1 : 0) : 0;
      return { isLeaf: true, prediction: leafValue };
    }

    // Track feature importance score
    this.featureImportance[bestFeature] += bestGiniDecrease * numSamples;

    // Recurse splits
    const leftX = bestLeftIdxs.map((idx) => X[idx]);
    const leftY = bestLeftIdxs.map((idx) => y[idx]);
    const rightX = bestRightIdxs.map((idx) => X[idx]);
    const rightY = bestRightIdxs.map((idx) => y[idx]);

    return {
      isLeaf: false,
      featureIndex: bestFeature,
      splitValue: bestSplitValue,
      left: this.buildTree(leftX, leftY, depth + 1, numFeatures),
      right: this.buildTree(rightX, rightY, depth + 1, numFeatures),
    };
  }

  predictProb(x: number[]): number {
    let node = this.root;
    while (node && !node.isLeaf) {
      const val = x[node.featureIndex!];
      if (val <= node.splitValue!) {
        node = node.left!;
      } else {
        node = node.right!;
      }
    }
    return node?.prediction ?? 0;
  }
}

// --- GRADIENT BOOSTING TREES (XGBOOST APPROXIMATION) ---
class XGBoostModel {
  trees: DecisionTree[] = [];
  learningRate = 0.1;
  basePrediction = 0.5;

  fit(X: number[][], y: number[], numEstimators = 10) {
    this.trees = [];
    const numSamples = X.length;
    
    // Set base predictions (probabilities converted back to log-odds or simple target)
    // We fit sequence of shallow trees on pseudo-residuals (residual = actual - predicted)
    let currentPreds = new Array(numSamples).fill(this.basePrediction);

    for (let t = 0; t < numEstimators; t++) {
      // Calculate residual targets
      const residuals = y.map((yi, idx) => yi - currentPreds[idx]);

      // Train a regression/classification tree approximation on residuals
      const tree = new DecisionTree();
      tree.maxDepth = 3;
      
      // We map the residual targets back into binary 0/1 thresholds for training our DT classifier
      const binarizedResiduals = residuals.map((res) => (res >= 0 ? 1 : 0));
      tree.fit(X, binarizedResiduals);

      // Update predictions
      for (let i = 0; i < numSamples; i++) {
        const treePred = tree.predictProb(X[i]);
        // Update prediction towards the actual value
        currentPreds[i] += this.learningRate * (treePred - 0.5);
        currentPreds[i] = Math.max(0.01, Math.min(0.99, currentPreds[i]));
      }

      this.trees.push(tree);
    }
  }

  predictProb(x: number[]): number {
    let pred = this.basePrediction;
    for (const tree of this.trees) {
      const treePred = tree.predictProb(x);
      pred += this.learningRate * (treePred - 0.5);
    }
    return Math.max(0, Math.min(1, pred));
  }
}

// --- MAIN ML COORDINDATOR FUNCTION ---
export function trainAndEvaluateModel(
  rawData: { [key: string]: any }[],
  featureNames: string[],
  targetColumnName: string,
  algorithm: AlgorithmType
): {
  metrics: ModelMetrics;
  scaler: Scaler;
  predictor: (scaledValues: number[]) => number;
} {
  // 1. Data Cleaning & Extraction
  const cleanRows = rawData.filter(
    (row) => row[targetColumnName] !== undefined && row[targetColumnName] !== null
  );

  // 2. Build standard scaler
  const scaler = buildScaler(cleanRows, featureNames);

  // 3. Scale dataset features
  const X_scaled = cleanRows.map((row) => {
    const s = scaleRecord(row, scaler, featureNames);
    return featureNames.map((f) => s[f]);
  });
  const y = cleanRows.map((row) => Number(row[targetColumnName]));

  // 4. Split train/test (80/20) with stable seeding shuffle
  const indices = Array.from({ length: X_scaled.length }, (_, i) => i);
  // deterministic-like randomizer shuffle so metrics don't jump erratically on simple renders
  indices.sort((a, b) => (Math.sin(a) * 10000 % 1) - (Math.sin(b) * 10000 % 1));

  const splitIdx = Math.floor(X_scaled.length * 0.8);
  const trainIndices = indices.slice(0, splitIdx);
  const testIndices = indices.slice(splitIdx);

  const X_train = trainIndices.map((i) => X_scaled[i]);
  const y_train = trainIndices.map((i) => y[i]);
  const X_test = testIndices.map((i) => X_scaled[i]);
  const y_test = testIndices.map((i) => y[i]);

  // 5. Training the requested classifier
  let predictor: (scaled: number[]) => number;
  let rawFeatureImportance: number[] = new Array(featureNames.length).fill(0);

  if (algorithm === "logistic_regression") {
    const lr = new LogisticRegression();
    lr.fit(X_train, y_train);
    predictor = (scaled) => lr.predictProb(scaled);
    // absolute coefficients as weight importance
    rawFeatureImportance = lr.weights.map((w) => Math.abs(w));
  } else if (algorithm === "svm") {
    const svm = new LinearSVM();
    svm.fit(X_train, y_train);
    predictor = (scaled) => svm.predictProb(scaled);
    rawFeatureImportance = svm.weights.map((w) => Math.abs(w));
  } else if (algorithm === "random_forest") {
    const tree = new DecisionTree();
    tree.maxDepth = 4;
    tree.fit(X_train, y_train);
    predictor = (scaled) => tree.predictProb(scaled);
    rawFeatureImportance = tree.featureImportance;
  } else {
    // xgboost
    const xgb = new XGBoostModel();
    xgb.fit(X_train, y_train, 12);
    predictor = (scaled) => xgb.predictProb(scaled);
    // aggregate trees importance
    rawFeatureImportance = new Array(featureNames.length).fill(0);
    for (const t of xgb.trees) {
      for (let j = 0; j < featureNames.length; j++) {
        rawFeatureImportance[j] += t.featureImportance[j] || 0;
      }
    }
  }

  // Normalize feature importance to scale to 0-100
  const maxImp = Math.max(...rawFeatureImportance) || 1e-5;
  const featureImportance = featureNames.map((name, idx) => ({
    name,
    score: Math.round((rawFeatureImportance[idx] / maxImp) * 100),
  })).sort((a, b) => b.score - a.score);

  // 6. Predict on test set to calculate metrics
  let tp = 0, fp = 0, fn = 0, tn = 0;
  const testProbabilities: { prob: number; actual: number }[] = [];

  for (let i = 0; i < X_test.length; i++) {
    const prob = predictor(X_test[i]);
    const actual = y_test[i];
    testProbabilities.push({ prob, actual });

    const predicted = prob >= 0.5 ? 1 : 0;
    if (actual === 1 && predicted === 1) tp++;
    else if (actual === 0 && predicted === 1) fp++;
    else if (actual === 1 && predicted === 0) fn++;
    else if (actual === 0 && predicted === 0) tn++;
  }

  // Defensive fallback to prevent NaN
  const testSize = X_test.length || 1;
  const accuracy = (tp + tn) / testSize;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  // 7. Compute ROC Points (scanning thresholds from 0.0 to 1.0)
  const rocPoints: { fpr: number; tpr: number }[] = [];
  const thresholds = Array.from({ length: 21 }, (_, i) => i / 20); // 0.0 to 1.0 with 0.05 increments

  for (const th of thresholds) {
    let t_tp = 0, t_fp = 0, t_fn = 0, t_tn = 0;
    for (const item of testProbabilities) {
      const pred = item.prob >= th ? 1 : 0;
      if (item.actual === 1 && pred === 1) t_tp++;
      else if (item.actual === 0 && pred === 1) t_fp++;
      else if (item.actual === 1 && pred === 0) t_fn++;
      else if (item.actual === 0 && pred === 0) t_tn++;
    }
    const tpr = t_tp + t_fn > 0 ? t_tp / (t_tp + t_fn) : 0;
    const fpr = t_fp + t_tn > 0 ? t_fp / (t_fp + t_tn) : 0;
    rocPoints.push({ fpr: parseFloat(fpr.toFixed(3)), tpr: parseFloat(tpr.toFixed(3)) });
  }

  // Sort ROC points by FPR to draw continuous curve
  rocPoints.sort((a, b) => a.fpr - b.fpr);
  // Ensure endpoints are present
  if (!rocPoints.some((p) => p.fpr === 0 && p.tpr === 0)) {
    rocPoints.unshift({ fpr: 0, tpr: 0 });
  }
  if (!rocPoints.some((p) => p.fpr === 1 && p.tpr === 1)) {
    rocPoints.push({ fpr: 1, tpr: 1 });
  }

  return {
    metrics: {
      accuracy,
      precision,
      recall,
      f1,
      confusionMatrix: { tp, fp, fn, tn },
      rocPoints,
      featureImportance,
    },
    scaler,
    predictor,
  };
}

// Simple raw CSV parser
export function parseCSV(text: string): { headers: string[]; rows: { [key: string]: any }[] } {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (lines.length === 0) return { headers: [], rows: [] };

  const headers = lines[0].split(",").map((h) => h.trim().replace(/^["']|["']$/g, ""));
  const rows: { [key: string]: any }[] = [];

  for (let i = 1; i < lines.length; i++) {
    const values = lines[i].split(",").map((v) => v.trim().replace(/^["']|["']$/g, ""));
    if (values.length !== headers.length) continue;

    const row: { [key: string]: any } = {};
    for (let j = 0; j < headers.length; j++) {
      const parsedNum = Number(values[j]);
      row[headers[j]] = isNaN(parsedNum) ? values[j] : parsedNum;
    }
    rows.push(row);
  }

  return { headers, rows };
}
