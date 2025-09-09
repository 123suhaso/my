#!/usr/bin/env bash
# Build and Install Script for LLM-APM Package
set -euo pipefail

echo "🚀 Starting LLM-APM package build and installation..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_status() { echo -e "${BLUE}[INFO]${NC} $1"; }
print_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
print_warning() { echo -e "${YELLOW}[WARNING]${NC} $1"; }
print_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# Ensure python3 exists and is a recent version
print_status "Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    print_error "Python 3 is not installed. Please install Python 3.8 or later."
    exit 1
fi

PYTHON_BIN="python3"
PYTHON_VERSION=$($PYTHON_BIN -c 'import sys; print("{}.{}".format(sys.version_info.major, sys.version_info.minor))')
print_success "Python $PYTHON_VERSION found"

# Ensure Python >= 3.8
if ! $PYTHON_BIN - <<'PY' 2>/dev/null
import sys
sys.exit(0 if sys.version_info >= (3,8) else 1)
PY
then
    print_error "Python 3.8 or later is required (found $PYTHON_VERSION)"
    exit 1
fi

# Check we are in project root
if [ ! -f "setup.py" ] && [ ! -f "pyproject.toml" ]; then
    print_error "setup.py or pyproject.toml not found. Run this script from the llm-apm root directory."
    exit 1
fi

# Create virtualenv if missing
if [ ! -d "venv" ]; then
    print_status "Creating virtual environment..."
    $PYTHON_BIN -m venv venv
    print_success "Virtual environment created"
else
    print_status "Using existing virtual environment"
fi

# Activate venv for convenience (still use explicit python/pip calls)
# shellcheck source=/dev/null
source venv/bin/activate

VENV_PY="./venv/bin/python"
VENV_PIP="$VENV_PY -m pip"

print_status "Upgrading pip and build tools..."
$VENV_PIP install --upgrade pip setuptools wheel build

print_status "Installing development dependencies..."
$VENV_PIP install pytest pytest-asyncio pytest-cov black flake8 mypy isort

# Build
print_status "Building the package..."
if [ -f "pyproject.toml" ]; then
    # Use python -m build for PEP 517 compatibility
    $VENV_PY -m build
else
    # Legacy fallback
    $VENV_PY setup.py sdist bdist_wheel
fi

# Install package in editable/development mode using the venv's pip
print_status "Installing llm-apm package in development mode..."
$VENV_PIP install -e .

# Install PostgreSQL dependencies (sync + async support)
print_status "Installing PostgreSQL dependencies..."
$VENV_PIP install psycopg2-binary "SQLAlchemy[asyncio]>=1.4.0" asyncpg

print_success "Package build and installation steps completed."

# Basic import test using venv python
print_status "Running basic import test..."
if $VENV_PY -c "import llm_apm; print('✓ Import successful')" ; then
    print_success "Package import test passed"
else
    print_error "Package import test failed"
    exit 1
fi

print_status "Package information:"
$VENV_PIP show llm-apm || print_warning "llm-apm not found in pip show (it may not have been installed correctly)"

echo
print_success "🎉 LLM-APM installation sequence completed!"
echo
echo "Next steps:"
echo "1. Ensure requirements needed for builds are included in the sdist. Add MANIFEST.in with 'include requirements.txt' OR move dependencies into pyproject.toml under [project].dependencies"
echo "2. Create a LICENSE file to silence setuptools warnings"
echo "3. Start Postgres (docker-compose recommended) and set environment variables for DB credentials before running the app."
echo
echo "Quick start:"
echo "  export AZURE_OPENAI_API_KEY='your-api-key'"
echo "  export AZURE_OPENAI_ENDPOINT='your-endpoint'"
echo "  $VENV_PY examples/fastapi_integration.py"
echo

# Deactivate venv if sourced
deactivate 2>/dev/null || true
