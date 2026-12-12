@0xd42c55c8c4e783f8;

struct SpectralCommand {
  argv @0 :List(Text);
}

struct HeldOrbitReceipt {
  temperatureK @0 :Float64;
  betaHartreeInverse @1 :Float64;
  cosines @2 :UInt32;
  mobileCoordinates @3 :UInt32;
  archivedActionOverHbar @4 :Float64;
  archiveIndex @5 :UInt32;
  inputs @6 :List(Input);

  struct Input {
    path @0 :Text;
    sha256 @1 :Text;
  }
}

struct SpectralScore {
  hillRaw @0 :Float64;
  kineticIntegral @1 :Float64;
  union {
    uniform @2 :Uniform;
    native @3 :Native;
  }

  struct Uniform {
    nodes @0 :UInt32;
    modes @1 :UInt32;
  }

  struct Native {
    determinantSign @0 :Int8;
    fredholmRatio @1 :Float64;
    nodes @2 :UInt32;
    support @3 :UInt32;
    hessians @4 :UInt32;
    order @5 :UInt32;
    fineOverBeta @6 :Float64;
    coarseOverBeta @7 :Float64;
    fdStepAngstrom @8 :Float64;
    scorerCommit @9 :Text;
    refinement @10 :Refinement;
    oracleDirectory @11 :Text;
    morseIndex @12 :Int32 = -1;
  }

  struct Refinement {
    levels @0 :UInt32;
    logChange @1 :Float64;
    logTolerance @2 :Float64;
  }
}

struct SpectralRefinement {
  levels @0 :List(SpectralScore);
}

struct ResolvedPrefactors {
  runs @0 :List(Run);

  struct Run {
    name @0 :Text;
    temperatureK @1 :Float64;
    source @2 :Text;
    hillRaw @3 :Float64;
    scores @4 :List(NamedScore);
  }

  struct NamedScore {
    name @0 :Text;
    score @1 :SpectralScore;
  }
}

struct GoswamiFactor {
  temperatureK @0 :Float64;
  betaC @1 :Float64;
  betaMax @2 :Float64;
  fdStepAngstrom @3 :Float64;
  logFlux @4 :Float64;
  logKemble @5 :Float64;
  logSteepest @6 :Float64;
  logG @7 :Float64;
  factorEstimate @8 :Float64;
  familyChange @9 :Float64;
  momentChange @10 :Float64;
  quadratureChange @11 :Float64;
  tailEstimate @12 :Float64;
  aboveChange @13 :Float64;
  actionConsistency @14 :Float64;
  gradientCalls @15 :UInt64;
  hessianProducts @16 :UInt64;
  samples @17 :List(OrbitSample);
  skippedBeta @18 :List(Float64);
  betaTarget @19 :Float64;

  struct OrbitSample {
    node @0 :UInt32;
    beta @1 :Float64;
    energy @2 :Float64;
    w0 @3 :Float64;
    f @4 :Float64;
    h @5 :Float64;
    hCoarse @6 :Float64;
    energySpread @7 :Float64;
  }
}

struct NativeSaddleCurvature {
  saddleSha256 @0 :Text;
  hessianEvPerAngstromSquared @1 :List(Float64);
}

struct NativeSeededChirp {
  surfaceLibrarySha256 @0 :Text;
  engineSha256 @1 :Text;
  paramsSha256 @2 :Text;
  saddleSha256 @3 :Text;
  seedSha256 @4 :Text;
  massesSha256 @5 :Text;
  temperatureK @6 :Float64;
  fdStepAngstrom @7 :Float64;
  seedCosines @8 :UInt32;
  forceRequests @9 :UInt64;
  nativeForceCalls @10 :UInt64;
  prescribedMap @11 :List(Float64);
  union {
    converged @12 :Result;
    refused @13 :Text;
  }
  saddleCurvatureSha256 @14 :Text;
  saddleCurvatureProducts @15 :UInt64;
  solverSeedCosines @16 :UInt32;
  projectionCosines @17 :UInt32;

  struct Result {
    logKappa @0 :Float64;
    errorEstimate @1 :Float64;
    saddleReferencedActionOverHbar @2 :Float64;
    saddleEnergyHartree @3 :Float64;
    chirpCentreRadians @4 :Float64;
    chirpWidth @5 :Float64;
    cosines @6 :UInt32;
    halfPeriodCollocationNodes @7 :UInt32;
    determinantPanels @8 :UInt32;
    morseIndex @9 :UInt32;
    physicalTimePathBohr @10 :List(List(Float64));
    betaPerHartree @11 :Float64;
    logInverseSaddlePartition @12 :Float64;
  }
}

struct NativeSeededChirpRate {
  chirpSha256 @0 :Text;
  archiveManifestSha256 @1 :Text;
  reactantHessianSha256 @2 :Text;
  reactantForceSha256 @3 :Text;
  actionReferenceSha256 @4 :Text;
  temperatureK @5 :Float64;
  betaPerHartree @6 :Float64;
  actionOverHbarReactant @7 :Float64;
  logInverseReactantPartition @8 :Float64;
  logInverseSaddlePartition @9 :Float64;
  logQuantumTstPerSecond @10 :Float64;
  logRatePerSecond @11 :Float64;
  logEnhancementErrorEstimate @12 :Float64;
}

struct HeldSupportSweep {
  archiveManifestSha256 @0 :Text;
  temperatureK @1 :Float64;
  rows @2 :List(Row);

  struct Row {
    omittedSupport @0 :UInt32;
    halfArcFraction @1 :Float64;
    timeSlices @2 :UInt32;
    interpolant @3 :Text;
    negativeModes @4 :UInt32;
    logAbsPrefactorChange @5 :Float64;
    smallestAbsolutePivot @6 :Float64;
  }
}

struct LiInstantonCheck {
  binarySha256 @0 :Text;
  forceCacheSha256 @1 :Text;
  energyMeV @2 :Float64;
  images @3 :UInt32;
  matchedGeometries @4 :UInt32;
  union {
    needsNative @5 :List(List(Float64));
    converged @6 :Path;
    refused @7 :Text;
  }
  referenceEnergyEv @8 :Float64;
  nativeTraceSha256 @9 :List(Text);
  lastMatchedBand @10 :List(List(Float64));
  requestedBand @11 :List(List(Float64));
  nativeForceSha256 @12 :List(Text);
  mixedForceSources @13 :Bool;
  nativeOnly @14 :Bool;
  seedRecordSha256 @15 :Text;
  seedBand @16 :SeedBand;
  rateSetup @17 :RateSetup;
  needsRateGeometries @18 :Bool;
  seedImages @19 :UInt32;
  # Projected velocity Verlet step; zero in records made before it was recorded, which used 0.1.
  timeStep @20 :Float64;

  enum SeedBand {
    archived @0;
    lastMatched @1;
    requested @2;
    resampled @3;
  }

  struct Path {
    temperatureK @0 :Float64;
    temperatureDynamicsK @1 :Float64;
    halfActionOverHbar @2 :Float64;
    iterations @3 :UInt32;
    positionsAngstrom @4 :List(List(Float64));
    rate @5 :Rate;
  }

  struct RateSetup {
    beads @0 :UInt32;
    targetTemperatureK @1 :Float64;
    temperatureToleranceK @2 :Float64;
    imageHessianStepAngstrom @3 :Float64;
    reactantEnergyEv @4 :Float64;
    reactantHessianSha256 @5 :Text;
  }

  struct Rate {
    logRatePerSecond @0 :Float64;
    logReactantPartition @1 :Float64;
    logRateReactantProduct @2 :Float64;
    negativeModes @3 :UInt32;
    retainedModes @4 :UInt32;
    imageCurvatureGeometries @5 :UInt64;
    replicaGeometries @6 :UInt64;
    maxOrbitResidualEvPerAngstrom @7 :Float64;
    rmsOrbitResidualEvPerAngstrom @8 :Float64;
  }
}

struct NativeForcePoint {
  coordinatesAngstrom @0 :List(Float64);
  energyEv @1 :Float64;
  forcesEvPerAngstrom @2 :List(Float64);
  scfResidual @3 :Float64;
  scfThreshold @4 :Float64;
  cpmdLogSha256 @5 :Text;
  requestSha256 @6 :Text;
  cpmdInputSha256 @7 :Text;
  cpmdGeometrySha256 @8 :Text;
}

struct NativeSupportResponse {
  support @0 :UInt32;
  displacementSeparationAngstrom @1 :Float64;
  cartesianHessianProductEvPerAngstromSquared @2 :List(Float64);
  measuredCurvatureEvPerAngstromSquared @3 :Float64;
  archivedCurvatureEvPerAngstromSquared @4 :Float64;
  productDifferenceNormEvPerAngstromSquared @5 :Float64;
  forcePacketSha256 @6 :List(Text);
  archiveManifestSha256 @7 :Text;
  directionSha256 @8 :Text;
  rows @9 :List(Row);

  struct Row {
    timeSlices @0 :UInt32;
    interpolant @1 :Text;
    transverseInterpolated @2 :Bool;
    negativeModes @3 :UInt32;
    logPrefactorChange @4 :Float64;
    smallestAbsolutePivot @5 :Float64;
  }
}

struct NativeTransverseProbe {
  support @0 :UInt32;
  archiveManifestSha256 @1 :Text;
  firstResponseSha256 @2 :Text;
  centreAngstrom @3 :List(Float64);
  cartesianUnitDirection @4 :List(Float64);
  halfStepAngstrom @5 :Float64;
  archivedCurvatureEvPerAngstromSquared @6 :Float64;
  interpolatedCurvaturesEvPerAngstromSquared @7 :List(Float64);
  predictions @8 :List(NativeSupportResponse.Row);
}

struct NativeTransverseResult {
  probeSha256 @0 :Text;
  forcePacketSha256 @1 :List(Text);
  cartesianHessianProductEvPerAngstromSquared @2 :List(Float64);
  measuredCurvatureEvPerAngstromSquared @3 :Float64;
  reciprocityDefectMassWeightedAtomic @4 :Float64;
  rows @5 :List(NativeSupportResponse.Row);
}

struct HarmonicTailAudit {
  temperatureK @0 :Float64;
  periodAtomicTime @1 :Float64;
  maximumOrbitForceGeometryMismatchAngstrom @2 :Float64;
  maximumCentreShiftAngstrom @3 :Float64;
  totalEnergyUlpEv @4 :Float64;
  softestHarmonicQuantumEv @5 :Float64;
  forceCacheSha256 @6 :Text;
  archiveManifestSha256 @7 :Text;
  cuts @8 :List(Cut);

  struct Cut {
    requestedRadiusAngstrom @0 :Float64;
    radiusAngstrom @1 :Float64;
    timeOverPeriod @2 :Float64;
    log10TurningEnergyEv @3 :Float64;
    relativeForceChangeResidual @4 :Float64;
    relativeMomentumResidual @5 :Float64;
  }
}

struct ThermalArcSeed {
  temperatureK @0 :Float64;
  periodInternal @1 :Float64;
  quadraticCentreAngstrom @2 :List(Float64);
  referenceConSha256 @3 :Text;
  centreConSha256 @4 :Text;
  centreRequestSha256 @5 :Text;
  forceCacheSha256 @6 :Text;
  clockAuditSha256 @7 :Text;
  cuts @8 :List(Cut);

  struct Cut {
    requestedRadiusAngstrom @0 :Float64;
    matchingRadiusSqrtAmuAngstrom @1 :Float64;
    matchingDirectionMassWeighted @2 :List(Float64);
    arcDurationInternal @3 :Float64;
    linkTimeWeights @4 :List(Float64);
    sourceRows @5 :List(UInt32);
    seedConFile @6 :Text;
    seedConSha256 @7 :Text;
  }
}

struct ThermalArcResidual {
  temperatureK @0 :Float64;
  seedSha256 @1 :Text;
  forceCacheSha256 @2 :Text;
  referenceEnergyEv @3 :Float64;
  union {
    quadraticCentre @4 :Void;
    nativeCentre @5 :Centre;
  }
  rows @6 :List(Row);
  harmonicCentreAngstrom @7 :List(Float64);

  struct Centre {
    packetSha256 @0 :Text;
    massWeightedGradientNorm @1 :Float64;
    measuredEnergyEv @2 :Float64;
    scfResidual @3 :Float64;
    scfThreshold @4 :Float64;
  }

  struct Row {
    cutRadiusAngstrom @0 :Float64;
    outgoingImages @1 :UInt32;
    actionOverHbar @2 :Float64;
    maximumArcForceResidualEvPerSqrtAmuAngstrom @3 :Float64;
    cutProjectedActionGradientSqrtEv @4 :Float64;
    signedDurationDerivativeEv @5 :Float64;
    meshSpacing @6 :MeshSpacing;
    maximumTimeStepInternal @7 :Float64;
    continuumAudit @8 :ContinuumAudit;
    primitiveAudit @9 :PrimitiveAudit;
    primitiveClock @10 :LinkClockAudit;
    linearTurn @11 :LinearTurnAudit;
  }

  enum MeshSpacing {
    spatial @0;
    time @1;
    allNative @2;
  }

  struct ContinuumAudit {
    actionOverHbar @0 :Float64;
    signedDurationDerivativeEv @1 :Float64;
    energyDefectSpanEv @2 :Float64;
  }

  struct PrimitiveAudit {
    actionOverHbar @0 :Float64;
    signedDurationDerivativeEv @1 :Float64;
    maximumArcForceResidualEvPerSqrtAmuAngstrom @2 :Float64;
    cutProjectedActionGradientSqrtEv @3 :Float64;
  }

  struct LinkClockAudit {
    arcDurationInternal @0 :Float64;
    linkTimeWeights @1 :List(Float64);
    actionOverHbar @2 :Float64;
    originalEnergyDefectSpanEv @3 :Float64;
    maximumEnergyResidualEv @4 :Float64;
    maximumArcForceResidualEvPerSqrtAmuAngstrom @5 :Float64;
    cutProjectedActionGradientSqrtEv @6 :Float64;
  }

  struct LinearTurnAudit {
    turnaroundDurationInternal @0 :Float64;
    outgoingLinkTimesInternal @1 :List(Float64);
    actionOverHbar @2 :Float64;
    terminalActionGradientSqrtEv @3 :Float64;
    maximumInteriorForceResidualEvPerSqrtAmuAngstrom @4 :Float64;
    predictedTurningPointAngstrom @5 :List(Float64);
  }
}

struct ThermalArcStep {
  temperatureK @0 :Float64;
  auditSha256 @1 :Text;
  seedSha256 @2 :Text;
  forceCacheSha256 @3 :Text;
  archiveManifestSha256 @4 :Text;
  referenceEnergyEv @5 :Float64;
  rows @6 :List(Row);
  selectedRow @7 :UInt32;
  harmonicCentreAngstrom @8 :List(Float64);

  struct Row {
    cutRadiusAngstrom @0 :Float64;
    interpolant @1 :Text;
    sourceRows @2 :List(UInt32);
    trialCoordinatesAngstrom @3 :List(List(Float64));
    nativePointIndices @4 :List(UInt32);
    projectedResidualBefore @5 :Float64;
    projectedResidualAfter @6 :Float64;
    actionBeforeOverHbar @7 :Float64;
    actionAfterOverHbar @8 :Float64;
    stepScale @9 :Float64;
    maximumAtomShiftAngstrom @10 :Float64;
    projectedLinearSolveResidual @11 :Float64;
    outgoingLinkTimesInternal @12 :List(Float64);
    turnaroundDurationInternal @13 :Float64;
  }
}

struct ThermalArcVerification {
  stepSha256 @0 :Text;
  requestSha256 @1 :Text;
  forcePacketSha256 @2 :List(Text);
  measuredActionOverHbar @3 :Float64;
  projectedResidualBefore @4 :Float64;
  measuredProjectedResidualAfter @5 :Float64;
  outgoingLinkTimesInternal @6 :List(Float64);
  turnaroundDurationInternal @7 :Float64;
}

struct ReflectedRateCheck {
  archiveManifestSha256 @0 :Text;
  archivedRateSha256 @1 :Text;
  temperatureK @2 :Float64;
  periodPerHartree @3 :Float64;
  actionOverHbar @4 :Float64;
  kineticIntegral @5 :Float64;
  archivedRatePerSecond @6 :Float64;
  rows @7 :List(Row);

  struct Row {
    beads @0 :UInt32;
    interpolant @1 :Text;
    evenNegativeModes @2 :UInt32;
    oddNegativeModes @3 :UInt32;
    logFluctuationPrefactor @4 :Float64;
    logRatePerSecond @5 :Float64;
  }
}

struct NativeHeldRateCheck {
  temperatureK @0 :Float64;
  planSha256 @1 :Text;
  reactantHessianSha256 @2 :Text;
  reactantEnergyEv @3 :Float64;
  kineticIntegral @4 :Float64;
  originalActionOverHbar @5 :Float64;
  fdStepAngstrom @6 :Float64;
  supports @7 :List(Support);
  actions @8 :List(Action);
  rows @9 :List(Row);
  energyDefectSpanEv @10 :Float64;
  nativeActionReferenceSha256 @11 :Text;
  reactantForceSha256 @12 :Text;
  endpointCurvatureModel @13 :Text;

  struct Support {
    timePerHartree @0 :Float64;
    energyEv @1 :Float64;
    centreForceSha256 @2 :Text;
    displacementForceSha256 @3 :List(Text);
    maximumAntisymmetryEvPerAngstromSquared @4 :Float64;
  }

  struct Action {
    interpolant @0 :Text;
    actionOverHbar @1 :Float64;
    directPotentialActionOverHbar @2 :Float64;
  }

  struct Row {
    beads @0 :UInt32;
    interpolant @1 :Text;
    evenNegativeModes @2 :Int32;
    oddNegativeModes @3 :Int32;
    logFluctuationPrefactor @4 :Float64;
    union {
      logRatePerSecond @5 :Float64;
      unresolved @6 :Text;
    }
  }
}

struct NativeActionReferenceCheck {
  archiveManifestSha256 @0 :Text;
  forceCacheSha256 @1 :Text;
  wellForceSha256 @2 :Text;
  baselineSha256 @3 :Text;
  temperatureK @4 :Float64;
  periodPerHartree @5 :Float64;
  reactantEnergyEv @6 :Float64;
  kineticIntegral @7 :Float64;
  originalActionOverHbar @8 :Float64;
  rows @9 :List(Row);

  struct Row {
    halfOrbitSamples @0 :UInt32;
    interpolant @1 :Text;
    actionOverHbar @2 :Float64;
    directPotentialActionOverHbar @3 :Float64;
    actionOnlyRateRatio @4 :Float64;
  }
}

struct TransferredFiftyRateCheck {
  archiveManifestSha256 @0 :Text;
  orbitSha256 @1 :Text;
  summarySha256 @2 :Text;
  profileSha256 @3 :Text;
  actionReferenceSha256 @4 :Text;
  wellForceSha256 @5 :Text;
  supportEvidenceSha256 @6 :List(Text);
  actionOverHbar @7 :Float64;
  kineticIntegral @8 :Float64;
  maximumPathSeparationMassWeightedBohr @9 :Float64;
  rows @10 :List(Row);

  struct Row {
    mapping @0 :Text;
    curvature @1 :Text;
    score @2 :NativeHeldRateCheck.Row;
  }
}

struct NativeColumnSensitivity {
  baselineSha256 @0 :Text;
  planSha256 @1 :Text;
  probeSha256 @2 :Text;
  forcePacketSha256 @3 :List(Text);
  tauOverPeriod @4 :Float64;
  leftSupportOverPeriod @5 :Float64;
  rightSupportOverPeriod @6 :Float64;
  rows @7 :List(Row);
  supportEvidenceSha256 @8 :List(Text);
  actionReferenceSha256 @9 :Text;

  struct Row {
    beads @0 :UInt32;
    interpolant @1 :Text;
    profile @2 :Text;
    halfStepAngstrom @3 :Float64;
    evenNegativeModes @4 :UInt32;
    oddNegativeModes @5 :UInt32;
    logPrefactorChange @6 :Float64;
    union {
      unresolvedRate @7 :Void;
      conditionalRatePerSecond @8 :Float64;
    }
    actionOverHbar @9 :Float64;
    supportOnlyLogPrefactorChange @10 :Float64;
  }
}

struct RetimedArcCheck {
  baselineSha256 @0 :Text;
  clockSha256 @1 :Text;
  seedSha256 @2 :Text;
  forceCacheSha256 @3 :Text;
  rows @4 :List(Row);

  struct Row {
    beads @0 :UInt32;
    cutRadiusAngstrom @1 :Float64;
    interpolant @2 :Text;
    evenNegativeModes @3 :UInt32;
    oddNegativeModes @4 :UInt32;
    kineticIntegral @5 :Float64;
    actionChangeOverHbar @6 :Float64;
    logFluctuationChange @7 :Float64;
    logKineticPrefactorChange @8 :Float64;
    union {
      unresolvedRate @9 :Void;
      ratePerSecond @10 :Float64;
    }
  }
}

struct KineticMassBound {
  coordinate @0 :Text;
  protonCoefficientMeVAngstromSquared @1 :Float64;
  temperatureK @2 :Float64;
  fitReplaySha256 @3 :Text;
  fittedCoefficientMeVAngstromSquared @4 :Float64;
  fittedConstantMassOverProton @5 :Float64;
  rows @6 :List(Row);

  struct Row {
    well @0 :Text;
    halfStepAngstrom @1 :Float64;
    coordinateAngstrom @2 :Float64;
    freeAtoms @3 :UInt32;
    geometrySha256 @4 :Text;
    spectrumSha256 @5 :Text;
    finiteDifferenceInputSha256 @6 :List(Text);
    lowestFrequencyCm @7 :Float64;
    highestFrequencyCm @8 :Float64;
    highFrequencyMassOverProton @9 :Float64;
    staticMassOverProton @10 :Float64;
    spectrumOnlyUpperBoundOverProton @11 :Float64;
    samples @12 :List(Sample);
    finiteDifferenceOriginSha256 @13 :Text;
    geometryInventorySha256 @14 :Text;
  }

  struct Sample {
    energyMeV @0 :Float64;
    massOverProton @1 :Float64;
  }
}
