# Endpoint candidate-search results

Complete. 130 of 130 tasks in readable source manifests passed validation.
See status.json for missing manifests and tasks.csv for individual task status.
On a partial run, tables describe only the validated tasks. status.json records the model backend
for each source experiment. Results for the mock backend only exercise the pipeline.

## Reading the tables

- paired.csv gives method minus reference on the same task, prompt, role and direction.
  The main COCO comparisons are endpoint8_path8 versus endpoint16 and versus endpoint8_random8.
  What’sUp provides endpoint-only comparisons on real photographs.
- methods.csv gives absolute method means. All methods replace eight visual tokens
  from the final image into the initial image at the same positions.
- signed_delta is the change in the requested direction, in logit-margin units.
  directional_success is the fraction exceeding the experiment’s score tolerance.
- Each of the three random pools has an equal vote. Random-control success is the fraction
  of individual pool effects above tolerance, computed before averaging over cases.
- Cases within each object-pair cluster are averaged, then pairs receive equal weight.
  The percentile 95% intervals resample object pairs 1,000 times with seed 42.
  A single pair has an undefined interval. Different pairs can share individual objects.
- cases.csv contains individual case means. Each task JSON preserves its seeds, candidate
  pools, exact token selection order, score trace and scoring costs. See inputs for model
  configuration and task identities. The greedy search evaluates 100 candidates per pool
  (16 + 15 + … + 9). The three random replicates each receive this same budget.
