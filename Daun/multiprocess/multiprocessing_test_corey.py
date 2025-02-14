import time

start=time.perf_counter()
start_process=time.process_time()

def do_something():
    print('Sleeping 1 second...')
    time.sleep(3)
    print('Done Sleeping...')
    
do_something()

finish=time.perf_counter()
finish_process=time.process_time()

print(f'Finished in {round(finish-start, 2)} second(s)')
print(f'Finished in {round(finish_process-start_process, 2)} second(s)')