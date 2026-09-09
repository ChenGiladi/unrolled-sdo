param(
    [switch]$PlanOnly,
    [switch]$Tests,
    [switch]$Figures,
    [switch]$RerunExpensiveConfirmation,
    [string]$RunRoot = "",
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
$Arguments = @((Join-Path $PSScriptRoot "..\reproduce.py"))
if ($PlanOnly) { $Arguments += "--plan" }
if ($Tests) { $Arguments += "--tests" }
if ($Figures) { $Arguments += "--figures" }
if ($RerunExpensiveConfirmation) { $Arguments += "--full-benchmarks" }
if ($RunRoot) { $Arguments += @("--output", $RunRoot) }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Reproduction failed with exit code $LASTEXITCODE" }
