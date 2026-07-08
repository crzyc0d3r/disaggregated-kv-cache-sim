from cache.process import run_disaggregated, run_in_process


def test_disaggregated_is_faster_than_in_process():
    in_process = run_in_process(n_requests=4)
    disaggregated = run_disaggregated(n_requests=4)
    assert disaggregated.wall_time_s < in_process.wall_time_s
