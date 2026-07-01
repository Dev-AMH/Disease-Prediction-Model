# 🩺 Disease Prediction Studio

[![React](https://img.shields.io/badge/React-18+-61DAFB?style=flat-for-the-badge&logo=react)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178C6?style=flat-for-the-badge&logo=typescript)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-6.x-646CFF?style=flat-for-the-badge&logo=vite)](https://vite.dev/)
[![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-4.0-06B6D4?style=flat-for-the-badge&logo=tailwindcss)](https://tailwindcss.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-for-the-badge)](https://opensource.org/licenses/MIT)

An advanced, interactive web-based **Disease Prediction & Clinical Machine Learning Studio** designed to help healthcare practitioners, researchers, and developers simulate, evaluate, and generate clinical diagnostic prediction reports. 

The application implements client-side machine learning classification models directly on medical datasets (e.g., Diabetes, Heart Disease), providing real-time risk assessment, customizable pipeline configurations (test-train splits, hyperparameter selection), and professional PDF report generation.

---

## ✨ Key Features

- **📊 Interactive ML Pipeline & Model Training**:
  - Live training of classification models directly in the browser.
  - Multi-algorithm selection (e.g., Logistic Regression, Naive Bayes, Decision Trees, K-Nearest Neighbors).
  - Dynamic customization of training parameters, including adjustable train-test split ratios.
  - Real-time validation metrics display: **Accuracy, Precision, Recall, and F1 Score**.

- **👤 Patient Demographics & Feature Input**:
  - Fully editable patient clinical profiling, including customizable **Reference ID**, **Patient Name**, **Age**, **Gender**, and **Attending Clinician**.
  - Interactive sliders and dropdown menus for inputting clinical biomarkers and features (e.g., glucose levels, cholesterol, blood pressure) aligned with the selected dataset schema.

- **🔮 Real-Time Risk Prognosis**:
  - Dynamic execution of trained model weights over inputted patient features.
  - Interactive prediction outcome displaying computed probability score alongside custom categorized **Clinical Risk Levels** (Low, Moderate, High).

- **📄 High-Fidelity PDF Clinical Reports**:
  - Fully integrated, custom-designed client-side PDF exporter utilizing `jsPDF`.
  - Downloads clean, clinical-grade executive reports complete with institutional headers, professional typographic pairings, grid-aligned diagnostic parameters, colored risk badges, clinician notes, and signature lines.

- **💾 Multiple Export Methods**:
  - Professional PDF download format.
  - Copyable formatted raw Markdown summaries.
  - Direct download of clinical summaries as `.md` files.
  - Triggering of native browser print options for paper records.

---

## 🛠️ Technology Stack

- **Frontend Core**: [React 18](https://reactjs.org/) + [TypeScript](https://www.typescriptlang.org/)
- **Build Tool**: [Vite](https://vite.dev/)
- **Styling**: [Tailwind CSS](https://tailwindcss.com/) for fully responsive fluid layout & modern typography pairings
- **Icons**: [Lucide React](https://lucide.dev/)
- **Document Generation**: [jsPDF](https://github.com/parallax/jsPDF) for vector-precise PDF creation

---

## 🚀 Getting Started

Follow these instructions to set up the project locally on your machine and run it in a development environment or compile a production-ready build.

### Prerequisites

Ensure you have **Node.js** (version 18.x or higher) and **npm** installed.

```bash
# Check Node.js version
node -v

# Check npm version
npm -v
```

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/disease-prediction-studio.git
   cd disease-prediction-studio
   ```

2. **Install all dependencies**:
   ```bash
   npm install
   ```

3. **Start the development server**:
   ```bash
   npm run dev
   ```
   *The server will boot up and will be accessible at `http://localhost:3000` or the port shown in your terminal.*

4. **Build the application for production**:
   ```bash
   npm run build
   ```
   *This compiles optimized static assets into the `/dist` directory, ready to be deployed to any static host (GitHub Pages, Netlify, Vercel, Cloud Run, etc.).*

5. **Lint and typecheck code**:
   ```bash
   npm run lint
   ```

---

## 📁 Project Directory Structure

```text
├── src/
│   ├── assets/              # App images and visual branding assets
│   ├── components/          # Reusable React UI components
│   ├── data/
│   │   └── datasets.ts      # Definitions & preloaded medical datasets
│   ├── utils/
│   │   └── ml.ts            # Browser-based ML algorithm trainer, math utilities & scales
│   ├── types.ts             # Strict TypeScript declarations (dataset, metrics, prognosis)
│   ├── App.tsx              # Main entry point & state management layout
│   ├── index.css            # Tailwind CSS directives & custom font/theme configuration
│   └── main.tsx             # React DOM root render
├── index.html               # SPA browser template wrapper
├── package.json             # Build commands, scripts & dependency list
├── tsconfig.json            # TypeScript engine configuration
└── vite.config.ts           # Vite Bundler configurations & plugins
```

---

## 📘 How it Works (Browser-Based Machine Learning)

The core ML engine is written entirely in native TypeScript within `/src/utils/ml.ts`. Instead of calling server-side cloud resources, it executes algorithms directly inside the user's browser:
1. **Dataset Parsing**: Loaded datasets (such as Diabetes registries or Heart Health trackers) are processed as matrix variables.
2. **Feature Scaling**: Biomarker values are normalized using standard min-max scaling to prevent attribute weight biases during model optimization.
3. **Model Fitting**: Algorithms (such as Logistic Regression with Stochastic Gradient Descent) fit coefficients against the training subset.
4. **Validation**: Test partition is passed through the fitted coefficients to calculate diagnostic quality (Accuracy, F1, Recall).
5. **Inference**: Active patient parameters are scaled and checked against optimized weights to output a definitive probability score and risk badge.

---

## 🤝 Contributing

Contributions to improve the machine learning algorithms, dataset libraries, or visual design of the report templates are highly welcome!

1. Fork the project.
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`).
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the Branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

*Disclaimer: This tool is intended strictly for educational, simulation, and software-evaluation purposes. It does not provide medical advice or official therapeutic diagnoses. All generated prediction assessments should be cross-verified with registered medical professionals.*
