# Plan for gamma-gun

1. Create solid voxel spheres of different densities (Python)
    - Use spheres function I wrote earlier
    --> Fill the rest of the sphere with silicate rock like structure
    - Adjust radiation lengths (look at Geant4 lengths)
2. Change Geant4 Experiment to detecting Gamma instead of mu (heavy C++ work, I LOVE IT! for real)
    - Search for different radtion lengths for gamma
    - Look for ways to unit test the individual files, since changing everything at once would be a mess (Geant4 libs?)
    - Adjust for gamma measurement:
        - mu.cc (gamma tracking and detection)
        - Detector files (gamma detection)
        - Stepping files (gamma tracking)
        - Construction (materials silicate rock and "more natural" occurences)
        - Constants (Detector Distance, may leave it for the case study)
    - Change make files for compilation
    - Build and run (or crash it :D)
Physics and generator files can be left alone, but check for consistency (radiation from the sun should be the same)
3. Adjust POCA for gamma?
