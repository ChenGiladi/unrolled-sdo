param(
    [switch]$DeepDataVerification,
    [switch]$RerunExpensiveConfirmation,
    [switch]$PlanOnly,
    [string]$RunRoot = ""
)

$ErrorActionPreference = "Stop"
$Root = [System.IO.Path]::GetFullPath($PSScriptRoot)
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $Root ".."))
$DataRoot = [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot "data"))
$ResultsRoot = [System.IO.Path]::GetFullPath((Join-Path $Root "results"))

$FrozenEvaluation = Join-Path $ResultsRoot "controlled_benchmark_v3\confirmation_seed_9680000000"
$FrozenInputs = Join-Path $FrozenEvaluation "inputs"
$FrozenProtocol = Join-Path $ResultsRoot "controlled_benchmark_v3\CONTROLLED_BENCHMARK_PROTOCOL_V3.md"
$CorrectiveProtocol = Join-Path $ResultsRoot "controlled_benchmark_v3\CORRECTIVE_TIMING_PROTOCOL.md"
$FrozenCorrectiveTiming = Join-Path $ResultsRoot "controlled_benchmark_v3\corrective_timing\corrective_timing_v1.json"
$CorrectedVerdict = Join-Path $ResultsRoot "controlled_benchmark_v3\CORRECTED_VERDICT_AUDIT.json"
$FrozenDeployment = Join-Path $ResultsRoot "controlled_benchmark_v3\deployment_timing\deployment_timing_seed_9680000000.json"
$FrozenMeasuredInjection = Join-Path $ResultsRoot "controlled_benchmark_v2\measured_injection_rev2_seed_9481000000"
$FrozenModel = Join-Path $ResultsRoot "controlled_benchmark_v2\model\unrolled_sdo_v2_parameters.json"
$DataVerifier = Join-Path $DataRoot "scripts\data_package.py"

$env:PYTHONPATH = $Root
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTEST_ADDOPTS = "-p no:cacheprovider"
Set-Location $Root

function Test-IsWithin([string]$Candidate, [string]$Tree) {
    $ResolvedCandidate = [System.IO.Path]::GetFullPath($Candidate)
    $ResolvedTree = [System.IO.Path]::GetFullPath($Tree).TrimEnd('\', '/')
    $Prefix = $ResolvedTree + [System.IO.Path]::DirectorySeparatorChar
    return $ResolvedCandidate.Equals(
        $ResolvedTree,
        [System.StringComparison]::OrdinalIgnoreCase
    ) -or $ResolvedCandidate.StartsWith(
        $Prefix,
        [System.StringComparison]::OrdinalIgnoreCase
    )
}

function Assert-RequiredPath([string]$Label, [string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "Missing $Label`: $Path"
    }
}

function Invoke-PythonStage([string]$Stage, [string[]]$Arguments) {
    Write-Host "[$Stage] python $($Arguments -join ' ')"
    & python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Stage failed with Python exit code $LASTEXITCODE."
    }
}

if ([string]::IsNullOrWhiteSpace($RunRoot)) {
    $RunRoot = Join-Path $Root ("reproduction_runs\v3_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
} elseif (-not [System.IO.Path]::IsPathRooted($RunRoot)) {
    $RunRoot = Join-Path $Root $RunRoot
}
$RunRoot = [System.IO.Path]::GetFullPath($RunRoot)

if ((Test-IsWithin $RunRoot $ResultsRoot) -or (Test-IsWithin $RunRoot $DataRoot)) {
    throw "RunRoot must be outside the immutable results and data trees: $RunRoot"
}

$RequiredPaths = [ordered]@{
    "v3 frozen evaluation" = $FrozenEvaluation
    "v3 frozen inputs" = $FrozenInputs
    "v3 frozen protocol" = $FrozenProtocol
    "corrective timing protocol" = $CorrectiveProtocol
    "frozen corrective timing" = $FrozenCorrectiveTiming
    "corrected v3 verdict" = $CorrectedVerdict
    "frozen deployment timing" = $FrozenDeployment
    "frozen measured-injection result" = $FrozenMeasuredInjection
    "frozen seven-layer model" = $FrozenModel
    "standalone data verifier" = $DataVerifier
}
foreach ($Entry in $RequiredPaths.GetEnumerator()) {
    Assert-RequiredPath $Entry.Key $Entry.Value
}

if ($PlanOnly) {
    Write-Host "Seven-layer controlled-v3 reproduction plan (read-only):"
    Write-Host "  RunRoot: $RunRoot"
    Write-Host "  1. Verify the standalone data package$(if ($DeepDataVerification) { ' deeply' } else { '' })."
    Write-Host "  2. Verify exact v3 frozen-input identity."
    Write-Host "  3. Run the cache-free test suite."
    Write-Host "  4. Recompute accuracy analysis from the frozen v3 result; reject its legacy timing-conformance verdict."
    Write-Host "  5. Validate the frozen corrective timing and corrected verdict while regenerating figures."
    Write-Host "  6. Regenerate submission visuals in RunRoot."
    if ($RerunExpensiveConfirmation) {
        Write-Host "  7. Rerun and separately analyze the expensive frozen v3 confirmation."
    } else {
        Write-Host "  7. Skip the expensive confirmation rerun (default)."
    }
    Write-Host "No file was created or modified."
    return
}

if (Test-Path -LiteralPath $RunRoot) {
    if ((Get-ChildItem -LiteralPath $RunRoot -Force | Measure-Object).Count -ne 0) {
        throw "RunRoot must be absent or empty: $RunRoot"
    }
} else {
    New-Item -ItemType Directory -Path $RunRoot | Out-Null
}

$DataArguments = @($DataVerifier, "verify")
if ($DeepDataVerification) {
    $DataArguments += "--deep"
}
Invoke-PythonStage "Standalone data verification" $DataArguments

Invoke-PythonStage "Frozen v3 input identity" @(
    $DataVerifier,
    "verify-run-inputs",
    $FrozenInputs
)

Invoke-PythonStage "Test suite" @(
    "-m",
    "pytest",
    "-q",
    "-p",
    "no:cacheprovider"
)

$AnalysisOutput = Join-Path $RunRoot "analysis_from_frozen_v3"
Invoke-PythonStage "Frozen v3 analysis" @(
    "scripts\analyze_controlled_benchmark_v2.py",
    "--benchmark-dir", $FrozenEvaluation,
    "--output-dir", $AnalysisOutput,
    "--protocol", $FrozenProtocol,
    "--deployment-timing-json", $FrozenDeployment,
    "--bootstrap-resamples", "10000",
    "--bootstrap-seed", "9683000000",
    "--report-name", "controlled_benchmark_v3_analysis"
)
Write-Warning "The legacy analyzer's timing/protocol verdict is not authoritative: it accepted 'none' as containing 'one' and the original run did not enforce or record one-thread control. Use the corrected verdict and frozen corrective timing."

$FigureOutput = Join-Path $RunRoot "figures_from_frozen_v3"
Invoke-PythonStage "V3 scientific figures" @(
    "scripts\make_figures.py",
    "--evaluation-dir", $FrozenEvaluation,
    "--deployment-json", $FrozenDeployment,
    "--protocol-md", $FrozenProtocol,
    "--corrective-timing-json", $FrozenCorrectiveTiming,
    "--corrective-protocol-md", $CorrectiveProtocol,
    "--corrected-audit-json", $CorrectedVerdict,
    "--output-dir", $FigureOutput
)

$SubmissionVisualOutput = Join-Path $RunRoot "submission_visuals_from_frozen_v3"
Invoke-PythonStage "V3 submission visuals" @(
    "scripts\make_submission_visuals.py",
    "--evaluation-dir", $FrozenEvaluation,
    "--measured-injection-dir", $FrozenMeasuredInjection,
    "--model-json", $FrozenModel,
    "--deployment-json", $FrozenDeployment,
    "--controlled-protocol-md", $FrozenProtocol,
    "--corrected-audit-json", $CorrectedVerdict,
    "--output-dir", $SubmissionVisualOutput,
    "--include-graphical-abstract"
)

if ($RerunExpensiveConfirmation) {
    $ConfirmationOutput = Join-Path $RunRoot "expensive_confirmation_rerun_seed_9680000000"
    Invoke-PythonStage "Expensive v3 confirmation rerun" @(
        "scripts\controlled_benchmark_v3.py",
        "--model-json", $FrozenModel,
        "--output-dir", $ConfirmationOutput,
        "--seed", "9680000000",
        "--validation-per-regime", "256",
        "--test-per-regime", "512",
        "--length", "256",
        "--sample-rate-hz", "1000000",
        "--signal-scale-adc", "200",
        "--energy-kev-per-adc", "0.089",
        "--threshold-grid-size", "96",
        "--minimum-distance", "1",
        "--tolerance", "5",
        "--runtime-repeats", "5"
    )

    Invoke-PythonStage "Rerun input identity" @(
        $DataVerifier,
        "verify-run-inputs",
        (Join-Path $ConfirmationOutput "inputs")
    )

    Invoke-PythonStage "Rerun v3 analysis" @(
        "scripts\analyze_controlled_benchmark_v2.py",
        "--benchmark-dir", $ConfirmationOutput,
        "--output-dir", (Join-Path $RunRoot "analysis_from_confirmation_rerun"),
        "--protocol", $FrozenProtocol,
        "--deployment-timing-json", $FrozenDeployment,
        "--bootstrap-resamples", "10000",
        "--bootstrap-seed", "9683000000",
        "--report-name", "controlled_benchmark_v3_rerun_analysis"
    )
    Write-Warning "The expensive rerun analyzer output is not an integrity-gate verdict; apply the corrective warm-up/thread protocol separately."
}

Write-Host "Reproduction completed successfully: $RunRoot"
Write-Host "Frozen results and standalone data were not overwritten."
