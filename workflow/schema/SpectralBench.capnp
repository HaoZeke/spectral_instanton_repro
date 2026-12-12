@0xe6b41c92a70f53d8;

using Rate = import "SpectralRate.capnp";

# Structured Cap'n Proto benchmark, HPC CPU/GPU scaling, and competitor
# head-to-head schema extending SpectralRate.capnp with rgconf-aligned
# provenance fields and readcon CON orbit references (replacing ad-hoc JSON).

struct HostProvenance {
  hostname @0 :Text;
  gitSha @1 :Text;
  slurmJobId @2 :Text;
  slurmPartition @3 :Text;
  slurmNodelist @4 :Text;
  slurmNodes @5 :UInt32;
  slurmNtasks @6 :UInt32;
  slurmCpusPerTask @7 :UInt32;
  slurmGpusPerNode @8 :UInt32;
  mpiBackend @9 :Text;
  mpiWorldSize @10 :UInt32;
  ompMaxThreads @11 :UInt32;
  stackhandsModules @12 :Text;
  timestampUtc @13 :Text;
}

struct GpuDeviceInfo {
  available @0 :Bool;
  deviceId @1 :Int32;
  deviceName @2 :Text;
  computeCapMajor @3 :Int32;
  computeCapMinor @4 :Int32;
  multiprocessorCount @5 :Int32;
  totalMemoryBytes @6 :UInt64;
  freeMemoryBytes @7 :UInt64;
  peakScratchBytes @8 :UInt64;
  driverVersion @9 :Int32;
  runtimeVersion @10 :Int32;
  cudaSoname @11 :Text;
  cusolverSoname @12 :Text;
  cublasSoname @13 :Text;
}

# Reference to a readcon CON v4 trajectory file or readcon-db LMDB corpus.
struct ConOrbitRef {
  system @0 :Text;
  temperatureK @1 :Float64;
  nFrames @2 :UInt32;
  nAtoms @3 :UInt32;
  conSpecVersion @4 :UInt32;
  conPath @5 :Text;
  conSha256 @6 :Text;
  readconDbPath @7 :Text;
}

struct HpcScalingEntry {
  system @0 :Text;
  dof @1 :UInt32;
  nModes @2 :UInt32;
  matrixDim @3 :UInt32;
  mpiRanks @4 :UInt32;
  threads @5 :UInt32;
  workers @6 :UInt32;
  backend @7 :Text;
  threadPolicy @8 :Text;
  trials @9 :UInt32;
  singleOrbitSeconds @10 :Float64;
  surfaceEvalSeconds @11 :Float64;
  gramAssemblySeconds @12 :Float64;
  eigensolveAndTailSeconds @13 :Float64;
  singleOrbitSpeedup @14 :Float64;
  maxDelta @15 :Float64;
  ladderRungs @16 :UInt32;
  ladderSeconds @17 :Float64;
  ladderSpeedup @18 :Float64;
  weakRungs @19 :UInt32;
  weakSeconds @20 :Float64;
  weakEfficiency @21 :Float64;
  halfAction @22 :Float64;
  logDetFredholm @23 :Float64;
  logDet3 @24 :Float64;
  gpuPeakScratchBytes @25 :UInt64;
  gpConditionSeconds @26 :Float64;
}

struct HpcScalingReport {
  schemaVersion @0 :UInt32 = 1;
  provenance @1 :HostProvenance;
  gpu @2 :GpuDeviceInfo;
  entries @3 :List(HpcScalingEntry);
  orbits @4 :List(ConOrbitRef);
}

struct GoswamiFactorRow {
  system @0 :Text;
  alpha @1 :Float64;
  rho @2 :Float64;
  temperatureK @3 :Float64;
  lnKappaExact @4 :Float64;
  instantonRelErr @5 :Float64;
  instantonRefused @6 :Bool;
  kembleRelErr @7 :Float64;
  goswamiRelErr @8 :Float64;
  goswamiLinVorosRelErr @9 :Float64;
  bellRelErr @10 :Float64;
  lnG @11 :Float64;
  lnGLinVoros @12 :Float64;
  lnKappaBase @13 :Float64;
  goswamiDynamicRelErr @14 :Float64;
  lnGDynamic @15 :Float64;
  lnZLaplace @16 :Float64;
  lnCDynamic @17 :Float64;
  lnCPsis @18 :Float64;
  lnCBridge @19 :Float64;
  psisKHat @20 :Float64;
  psisEss @21 :Float64;
  bridgeRrmse @22 :Float64;
  energyMap @23 :Float64;
  energySkewness @24 :Float64;
  dynamicTier @25 :Text;
}

struct GoswamiFactorReport {
  schemaVersion @0 :UInt32 = 1;
  provenance @1 :HostProvenance;
  rows @2 :List(GoswamiFactorRow);
  nativeFactors @3 :List(Rate.GoswamiFactor);
}

struct CompetitorBenchmarkEntry {
  system @0 :Text;
  code @1 :Text;
  variant @2 :Text;
  temperatureK @3 :Float64;
  beadsOrModes @4 :UInt32;
  status @5 :Text;
  converged @6 :Bool;
  log10RatePerS @7 :Float64;
  lnKappa @8 :Float64;
  relError @9 :Float64;
  wallSeconds @10 :Float64;
  wallIqrLo @11 :Float64;
  wallIqrHi @12 :Float64;
  samples @13 :UInt32;
  energyCalls @14 :UInt64;
  gradientCalls @15 :UInt64;
  hessianCalls @16 :UInt64;
  hvpCalls @17 :UInt64;
  maxResidualEvPerAng @18 :Float64;
  sourceSha256 @19 :Text;
  notes @20 :Text;
}

struct CompetitorBenchmarkReport {
  schemaVersion @0 :UInt32 = 1;
  provenance @1 :HostProvenance;
  entries @2 :List(CompetitorBenchmarkEntry);
  orbits @3 :List(ConOrbitRef);
  liChecks @4 :List(Rate.LiInstantonCheck);
  spectralScores @5 :List(Rate.SpectralScore);
}

struct MlipInstantonRow {
  model @0 :Text;
  system @1 :Text;
  method @2 :Text;
  temperatureK @3 :Float64;
  barrierKcal @4 :Float64;
  nuBarrierCm1 @5 :Float64;
  tcK @6 :Float64;
  actionS @7 :Float64;
  lnKappa @8 :Float64;
  kappa @9 :Float64;
  hessianCalls @10 :UInt64;
  gradientCalls @11 :UInt64;
  wallSeconds @12 :Float64;
  nNeg @13 :Int32;
}

struct QmcDmcPointRow {
  idx @0 :UInt32;
  label @1 :Text;
  r1Bohr @2 :Float64;
  r2Bohr @3 :Float64;
  thetaDeg @4 :Float64;
  eUhfHa @5 :Float64;
  ePbe0Ha @6 :Float64;
  eCcsdtHa @7 :Float64;
  eDmcHa @8 :Float64;
  sigmaDmcHa @9 :Float64;
  samplesEff @10 :UInt64;
  blocks @11 :UInt32;
  discardedMser @12 :UInt32;
  sections @13 :UInt32;
  plateau @14 :Bool;
  plateauLevel @15 :UInt32;
  qmcWallSeconds @16 :Float64;
  gpDeltaMeanHa @17 :Float64;
  gpDeltaStdHa @18 :Float64;
}

struct QmcRateRow {
  system @0 :Text;
  levelOfTheory @1 :Text;
  temperatureK @2 :Float64;
  barrierKcal @3 :Float64;
  barrierErrKcal @4 :Float64;
  tcK @5 :Float64;
  lnKappa @6 :Float64;
  lnKappaLo95 @7 :Float64;
  lnKappaHi95 @8 :Float64;
  rateCm3MolS @9 :Float64;
  rateLo95 @10 :Float64;
  rateHi95 @11 :Float64;
  qmcEvaluations @12 :UInt32;
  wallSeconds @13 :Float64;
}

struct QmcMlipBenchmarkReport {
  schemaVersion @0 :UInt32 = 1;
  provenance @1 :HostProvenance;
  mlipRows @2 :List(MlipInstantonRow);
  dmcPoints @3 :List(QmcDmcPointRow);
  qmcRates @4 :List(QmcRateRow);
}
