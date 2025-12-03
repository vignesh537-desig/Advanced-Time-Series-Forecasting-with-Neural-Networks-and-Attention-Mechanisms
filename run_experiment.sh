#!/bin/bash

# Quick Experiment Runner Script
# Runs the complete time series forecasting pipeline

echo "=================================================="
echo "Time Series Forecasting with Attention-LSTM"
echo "=================================================="
echo ""

# Check if virtual environment is activated
if [[ -z "$VIRTUAL_ENV" ]]; then
    echo "⚠️  Warning: No virtual environment detected"
    echo "   Consider activating one: source venv/bin/activate"
    echo ""
fi

# Check if dependencies are installed
echo "Checking dependencies..."
python -c "import torch, numpy, pandas, sklearn, matplotlib, seaborn, optuna" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Some dependencies are missing!"
    echo "   Run: pip install -r requirements.txt"
    exit 1
fi
echo "✅ All dependencies found"
echo ""

# Parse command line arguments for experiment type
EXPERIMENT_TYPE=${1:-quick}

case $EXPERIMENT_TYPE in
    quick)
        echo "Running QUICK experiment (fast, for testing)..."
        echo "  - 5,000 samples"
        echo "  - 50 epochs"
        echo "  - No optimization"
        echo "  - Expected time: ~6-10 minutes (GPU) / ~20-30 minutes (CPU)"
        echo ""
        python main.py \
            --n_samples 5000 \
            --epochs 50 \
            --patience 10 \
            --output_dir results_quick
        ;;
    
    standard)
        echo "Running STANDARD experiment (balanced)..."
        echo "  - 10,000 samples"
        echo "  - 100 epochs"
        echo "  - No optimization"
        echo "  - Expected time: ~15-20 minutes (GPU) / ~45-60 minutes (CPU)"
        echo ""
        python main.py \
            --n_samples 10000 \
            --epochs 100 \
            --patience 15 \
            --output_dir results_standard
        ;;
    
    optimized)
        echo "Running OPTIMIZED experiment (with hyperparameter tuning)..."
        echo "  - 10,000 samples"
        echo "  - Hyperparameter optimization (30 trials)"
        echo "  - 100 epochs per trial"
        echo "  - Expected time: ~2-3 hours (GPU) / ~6-8 hours (CPU)"
        echo ""
        python main.py \
            --n_samples 10000 \
            --optimize \
            --n_trials 30 \
            --epochs 100 \
            --patience 15 \
            --output_dir results_optimized
        ;;
    
    full)
        echo "Running FULL experiment (comprehensive, best results)..."
        echo "  - 15,000 samples"
        echo "  - Hyperparameter optimization (50 trials)"
        echo "  - 150 epochs per trial"
        echo "  - Expected time: ~4-5 hours (GPU) / ~12-15 hours (CPU)"
        echo ""
        python main.py \
            --n_samples 15000 \
            --optimize \
            --n_trials 50 \
            --epochs 150 \
            --patience 20 \
            --output_dir results_full
        ;;
    
    custom)
        echo "Running CUSTOM experiment (with your parameters)..."
        echo "  - Pass additional arguments after 'custom'"
        echo ""
        shift
        python main.py "$@"
        ;;
    
    *)
        echo "Usage: ./run_experiment.sh [EXPERIMENT_TYPE]"
        echo ""
        echo "Experiment types:"
        echo "  quick      - Fast experiment for testing (~10 min)"
        echo "  standard   - Standard configuration (~20 min)"
        echo "  optimized  - With hyperparameter optimization (~3 hrs)"
        echo "  full       - Comprehensive experiment (~5 hrs)"
        echo "  custom     - Custom parameters (pass args after 'custom')"
        echo ""
        echo "Examples:"
        echo "  ./run_experiment.sh quick"
        echo "  ./run_experiment.sh optimized"
        echo "  ./run_experiment.sh custom --n_samples 8000 --epochs 80"
        exit 1
        ;;
esac

# Check if run was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "=================================================="
    echo "✅ Experiment completed successfully!"
    echo "=================================================="
    echo ""
    echo "Results saved to: $OUTPUT_DIR"
    echo ""
    echo "Next steps:"
    echo "  1. View visualizations: Open PNG files in results directory"
    echo "  2. Review metrics: Check CSV files for detailed results"
    echo "  3. Read report: See PROJECT_REPORT.md for analysis"
else
    echo ""
    echo "=================================================="
    echo "❌ Experiment failed!"
    echo "=================================================="
    echo ""
    echo "Troubleshooting:"
    echo "  1. Check error messages above"
    echo "  2. Verify dependencies: pip install -r requirements.txt"
    echo "  3. Try with fewer samples: --n_samples 3000"
    echo "  4. Reduce batch size: --batch_size 32"
    echo "  5. See SETUP_GUIDE.md for more help"
fi
