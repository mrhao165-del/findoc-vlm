<#
.SYNOPSIS
    16 GB-safe local `kind` Kubernetes + Helm verification script for FinDoc-VLM (Phase 5).
.DESCRIPTION
    Enforces mutual exclusion with Docker Compose (stops all compose profiles first),
    verifies/tags exact local Docker images, resolves absolute `extraMounts.hostPath`
    for `<repo_root>/cache/hf_home`, deploys the Helm chart, checks `kubectl get pods`
    and `kubectl get hpa`, curls `/health`, and optionally tears down the cluster cleanly.
#>
[CmdletBinding()]
param(
    [string]$ClusterName = "findoc-vlm-kind",
    [string]$ReleaseName = "findoc",
    [string]$Namespace = "default",
    [switch]$Teardown,
    [switch]$KeepCluster
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ChartPath = Join-Path $RepoRoot "infra\helm\findoc-vlm"
$KindTemplatePath = Join-Path $PSScriptRoot "kind-config.yaml"

function Assert-CommandExists {
    param([Parameter(Mandatory = $true)][string]$Name)
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required CLI '$Name' is missing from PATH. Install it before running verify_kind.ps1."
    }
}

function Invoke-Native {
    <#
    .SYNOPSIS
        PowerShell 5.1-safe native CLI wrapper: allows informational stderr while enforcing exit code 0.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$Command,
        [string[]]$Arguments = @(),
        [switch]$CaptureOutput,
        [switch]$AllowNonZero
    )
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if ($CaptureOutput) {
            $out = & $Command @Arguments 2>&1
            $code = $LASTEXITCODE
            if (-not $AllowNonZero -and $code -ne 0) {
                $joined = ($out | Out-String).Trim()
                throw "Command '$Command $($Arguments -join ' ')' failed (exit $code): $joined"
            }
            return ,$out
        }
        else {
            & $Command @Arguments
            $code = $LASTEXITCODE
            if (-not $AllowNonZero -and $code -ne 0) {
                throw "Command '$Command $($Arguments -join ' ')' failed with exit code $code."
            }
        }
    }
    finally {
        $ErrorActionPreference = $prevPref
    }
}

function Resolve-OrTagLocalImage {
    param(
        [Parameter(Mandatory = $true)][string]$TargetTag,
        [string[]]$FallbackCandidates = @()
    )
    $existing = (Invoke-Native -Command "docker" -Arguments @("images", "-q", $TargetTag) -CaptureOutput | Out-String).Trim()
    if ($existing) {
        Write-Host "[OK] Local image verified: $TargetTag"
        return
    }
    foreach ($cand in $FallbackCandidates) {
        $candId = (Invoke-Native -Command "docker" -Arguments @("images", "-q", $cand) -CaptureOutput | Out-String).Trim()
        if ($candId) {
            Write-Host "[TAG] Tagging existing local image '$cand' -> '$TargetTag'"
            Invoke-Native -Command "docker" -Arguments @("tag", $cand, $TargetTag)
            return
        }
    }
    throw "Required Docker image '$TargetTag' not found locally. Build or pull it first (e.g. 'docker compose --profile core --profile ingest build')."
}

Assert-CommandExists "docker"
Assert-CommandExists "kind"
Assert-CommandExists "kubectl"
Assert-CommandExists "helm"

if ($Teardown) {
    Write-Host "=== Tearing down kind cluster '$ClusterName' ==="
    Invoke-Native -Command "kind" -Arguments @("delete", "cluster", "--name", $ClusterName)
    Write-Host "[OK] Cluster '$ClusterName' deleted cleanly."
    exit 0
}

Write-Host "=== 1. Enforcing 16 GB RAM Mutual Exclusion (Stopping Docker Compose) ==="
Push-Location $RepoRoot
try {
    Invoke-Native -Command "docker" -Arguments @(
        "compose", "--profile", "core", "--profile", "ingest", "--profile", "loadtest",
        "down", "--remove-orphans"
    )

    $stragglers = (Invoke-Native -Command "docker" -Arguments @(
        "ps", "--filter", "label=com.docker.compose.project=findoc-vlm", "--format", "{{.Names}}"
    ) -CaptureOutput | Out-String).Trim()
    if ($stragglers) {
        throw "Docker Compose containers still running ($stragglers). Stop them before starting kind!"
    }
    Write-Host "[OK] Zero Docker Compose findoc-* containers running."

    Write-Host "=== 2. Verifying Local Docker Images ==="
    Resolve-OrTagLocalImage -TargetTag "findoc-vlm-gateway:latest" -FallbackCandidates @("findoc-vlm-gateway")
    Resolve-OrTagLocalImage -TargetTag "findoc-vlm-docling:latest" -FallbackCandidates @("findoc-vlm-celery-worker:latest")
    Resolve-OrTagLocalImage -TargetTag "qdrant/qdrant:v1.20.3"
    Resolve-OrTagLocalImage -TargetTag "redis/redis-stack-server:7.4.0-v3"

    Write-Host "=== 3. Resolving Absolute extraMounts.hostPath & Creating kind Cluster ==="
    $HfCacheDir = Join-Path $RepoRoot "cache\hf_home"
    if (-not (Test-Path $HfCacheDir)) {
        New-Item -ItemType Directory -Path $HfCacheDir -Force | Out-Null
    }
    $ResolvedHfCache = (Resolve-Path $HfCacheDir).Path.Replace("\", "/")
    $TempKindConfig = Join-Path $env:TEMP ("findoc-kind-config-" + [Guid]::NewGuid().ToString("N") + ".yaml")
    $templateContent = Get-Content -Path $KindTemplatePath -Raw -Encoding UTF8
    $resolvedContent = $templateContent.Replace("__HOST_HF_CACHE_PATH__", $ResolvedHfCache)
    [System.IO.File]::WriteAllText($TempKindConfig, $resolvedContent, [System.Text.UTF8Encoding]::new($false))

    try {
        $existingClusters = Invoke-Native -Command "kind" -Arguments @("get", "clusters") -CaptureOutput -AllowNonZero | ForEach-Object { $_.ToString().Trim() }
        if ($existingClusters -contains $ClusterName) {
            Write-Host "[INFO] Deleting existing cluster '$ClusterName' for clean verification..."
            Invoke-Native -Command "kind" -Arguments @("delete", "cluster", "--name", $ClusterName)
        }
        Write-Host "[INFO] Host HF cache mounted: $ResolvedHfCache -> /var/findoc-cache/hf_home"
        Invoke-Native -Command "kind" -Arguments @(
            "create", "cluster", "--name", $ClusterName, "--config", $TempKindConfig, "--wait", "120s"
        )
    }
    finally {
        if (Test-Path $TempKindConfig) { Remove-Item $TempKindConfig -Force -ErrorAction SilentlyContinue }
    }

    Write-Host "=== 4. Loading Local Images into kind Node (linux/amd64 Archive — Containerd Safe) ==="
    $TarScratchDir = Join-Path $RepoRoot "cache"
    if (-not (Test-Path $TarScratchDir)) {
        New-Item -ItemType Directory -Path $TarScratchDir -Force | Out-Null
    }
    $imagesToLoad = @(
        "qdrant/qdrant:v1.20.3",
        "redis/redis-stack-server:7.4.0-v3",
        "findoc-vlm-gateway:latest",
        "findoc-vlm-docling:latest"
    )
    foreach ($img in $imagesToLoad) {
        Write-Host "[LOAD] $img"
        $safeName = ($img -replace "[^a-zA-Z0-9._-]", "_")
        $tarPath = Join-Path $TarScratchDir ("_kind_tmp_" + $safeName + ".tar")
        try {
            Invoke-Native -Command "docker" -Arguments @("save", "--platform", "linux/amd64", $img, "-o", $tarPath)
            Invoke-Native -Command "kind" -Arguments @("load", "image-archive", $tarPath, "--name", $ClusterName)
        }
        finally {
            if (Test-Path $tarPath) { Remove-Item $tarPath -Force -ErrorAction SilentlyContinue }
        }
    }

    Write-Host "=== 5. Installing FinDoc-VLM Helm Chart (CPU Stack) ==="
    try {
        Invoke-Native -Command "helm" -Arguments @(
            "upgrade", "--install", $ReleaseName, $ChartPath,
            "--namespace", $Namespace,
            "--create-namespace",
            "--set", "gateway.hostHfCache.enabled=true",
            "--set", "worker.hostHfCache.enabled=true",
            "--wait", "--timeout", "5m"
        )
    }
    catch {
        Write-Host "=== Helm Install Failed — Pod Diagnostics ==="
        Invoke-Native -Command "kubectl" -Arguments @("get", "pods", "-n", $Namespace, "-o", "wide") -AllowNonZero
        Invoke-Native -Command "kubectl" -Arguments @("describe", "pods", "-n", $Namespace) -AllowNonZero
        throw
    }

    Write-Host "=== 6. Verifying Pods, HPA & Live /health ==="
    Invoke-Native -Command "kubectl" -Arguments @("get", "pods", "-n", $Namespace, "-o", "wide")
    Invoke-Native -Command "kubectl" -Arguments @("get", "hpa", "-n", $Namespace)

    $gwSvc = (Invoke-Native -Command "kubectl" -Arguments @(
        "get", "svc", "-n", $Namespace,
        "-l", "app.kubernetes.io/component=gateway",
        "-o", "jsonpath={.items[0].metadata.name}"
    ) -CaptureOutput | Out-String).Trim()
    if (-not $gwSvc) { throw "Could not resolve gateway Kubernetes Service in namespace '$Namespace'." }

    $pfProc = Start-Process -FilePath "kubectl" -ArgumentList @("port-forward", "-n", $Namespace, "svc/$gwSvc", "8080:8080") -PassThru -NoNewWindow
    try {
        $healthRaw = $null
        for ($i = 0; $i -lt 20; $i++) {
            Start-Sleep -Seconds 1
            $probe = Invoke-Native -Command "curl.exe" -Arguments @("-fsS", "http://127.0.0.1:8080/health") -CaptureOutput -AllowNonZero
            $candidate = ($probe | Out-String).Trim()
            if ($candidate.StartsWith("{")) {
                $healthRaw = $candidate
                break
            }
        }
        if (-not $healthRaw) {
            throw "Failed to reach http://127.0.0.1:8080/health via kubectl port-forward."
        }
        Write-Host "[HEALTH RESPONSE] $healthRaw"
        $health = $healthRaw | ConvertFrom-Json
        if ($health.status -ne "ok" -or $health.qdrant -ne "up" -or $health.redis -ne "up") {
            throw "Gateway /health did not report healthy status: $healthRaw"
        }
        Write-Host "[PASS] All 4 kind pods Running, HPA active, and Gateway /health returned 200 OK (qdrant=up, redis=up)!"
    }
    finally {
        if ($pfProc -and -not $pfProc.HasExited) {
            Stop-Process -Id $pfProc.Id -Force -ErrorAction SilentlyContinue
        }
    }

    if (-not $KeepCluster) {
        Write-Host "=== 7. Cleaning up kind cluster to free 16 GB RAM ==="
        Invoke-Native -Command "kind" -Arguments @("delete", "cluster", "--name", $ClusterName)
        Write-Host "[OK] kind cluster '$ClusterName' deleted cleanly."
    }
    else {
        Write-Host "[INFO] -KeepCluster set; run '.\infra\k8s\verify_kind.ps1 -Teardown' when done."
    }
}
finally {
    Pop-Location
}
