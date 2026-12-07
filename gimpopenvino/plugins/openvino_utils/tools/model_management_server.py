import os
import json
import sys
import socket
import ast
import traceback
import logging as log
from pathlib import Path
import psutil
import threading

sys.path.extend([os.path.join(os.path.dirname(os.path.realpath(__file__)), "openvino_common")])
sys.path.extend([os.path.join(os.path.dirname(os.path.realpath(__file__)), "..","openvino_utils","tools")])

from gimpopenvino.plugins.openvino_utils.tools.tools_utils import get_weight_path
from gimpopenvino.plugins.openvino_utils.tools.model_manager import ModelManager

HOST = "127.0.0.1"  # Standard loopback interface address (localhost)
PORT = 65434  # Port to listen on (stable_diffusion_ov_server uses port 65432 &  65433)

# This function is run on a dedicated thread when a new connection is established.
def run_connection_routine(model_manager, conn):
    with conn:
        while True:
            data = conn.recv(1024)

            if not data:
                break

            if data.decode() == "kill":
                os._exit(0)
            if data.decode() == "ping":
                conn.sendall(data)
                continue

            # request to get the details and state of all supported models
            if data == b"get_all_model_details_v2":
                payload = json.dumps(model_manager.get_all_model_details()).encode("utf-8")
                conn.sendall(len(payload).to_bytes(4, "big") + payload)
                continue

            if data.decode() == "get_all_model_details":

                # get the list of installed models, and installable model details.
                installed_models, installable_model_details = model_manager.get_all_model_details()

                # Send the list of installed models
                num_installed_models = len(installed_models)
                conn.sendall(bytes(str(num_installed_models), 'utf-8'))
                data = conn.recv(1024) # <-wait for ack
                for i in range(0, num_installed_models):
                    for detail in ["name", "id"]:
                        conn.sendall(bytes(installed_models[i][detail], 'utf-8'))
                        data = conn.recv(1024) # <-wait for ack

                # Send the installable model details
                num_installable_models = len(installable_model_details)
                conn.sendall(bytes(str(num_installable_models), 'utf-8'))
                data = conn.recv(1024) # <-wait for ack
                for i in range(0, num_installable_models):
                    for detail in ["name", "description", "id", "install_status"]:
                        conn.sendall(bytes(installable_model_details[i][detail], 'utf-8'))
                        data = conn.recv(1024) # <-wait for ack

                continue

            # request to install a model.
            if data.decode() == "install_model":
               #send ack
               conn.sendall(data)

               #get model id.
               #TODO: Need a timeout here.
               model_id = conn.recv(1024).decode()

               started = model_manager.start_install(model_id)
               if not started:
                   print(model_id, "is already currently installing!")

               conn.sendall(b"started" if started else b"already_installing")

               continue

            # request to get the status of a model that is getting installed.
            if data.decode() == "install_status":

                # send ack
                conn.sendall(data)

                # Get the model-id that we are interested in.
                data = conn.recv(1024)
                model_id = data.decode()

                details = model_manager.get_install_status(model_id)

                conn.sendall(details["state"].encode("utf-8"))
                data = conn.recv(1024) # <- get ack

                conn.sendall(details["status"].encode("utf-8"))
                data = conn.recv(1024) # <- get ack

                conn.sendall(str(details["percent"]).encode("utf-8"))
                data = conn.recv(1024) # <- get ack

                continue

            if data.decode() == "error_details":
                # send ack
                conn.sendall(data)

                # Get the model-id that we are interested in.
                data = conn.recv(1024)
                model_id = data.decode()

                summary, details = model_manager.get_error_details(model_id)
                details_bytes = details.encode("utf-8")

                # first, send the summary
                conn.sendall(bytes(summary, 'utf-8'))
                data = conn.recv(1024) # <- get ack

                # Send the byte length first so the client can read the complete
                # traceback instead of assuming it fits into one recv().
                conn.sendall(str(len(details_bytes)).encode("utf-8"))
                data = conn.recv(1024) # <- get ack

                conn.sendall(details_bytes)
                conn.recv(1024) # <- get ack


                continue

            if data.decode() == "install_cancel":
                # send ack
                conn.sendall(data)

                # Get the model-id that we are interested in.
                data = conn.recv(1024)
                model_id = data.decode()

                #send ack
                conn.sendall(data)

                cancelled = model_manager.cancel_install(model_id)
                if not cancelled:
                    print(model_id, "does not have an active installation to cancel.")

                continue

            print("Warning! Unsupported command sent: ", data.decode())

def run():
    weight_path = get_weight_path()

    #Move to a temporary working directory in a known place.
    # This is where we'll be downloading stuff to, etc.
    tmp_working_dir=os.path.join(weight_path, '..', 'mms_tmp')

    #if this dir doesn't exist, create it.
    if not os.path.isdir(tmp_working_dir):
        os.mkdir(tmp_working_dir)

    # go there.
    os.chdir(tmp_working_dir)

    model_manager = ModelManager(weight_path)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((HOST, PORT))
        s.listen()
        while True:
            conn, addr = s.accept()

            #Run this connection on a dedicated thread. This allows multiple connections to be present at once.
            conn_thread = threading.Thread(target=run_connection_routine, args=(model_manager, conn))
            conn_thread.start()



def start():

    run_thread = threading.Thread(target=run, args=())
    run_thread.start()

    gimp_proc = None
    for proc in psutil.process_iter():
        if "gimp" in proc.name():
            gimp_proc = proc
            break

    if gimp_proc:
        psutil.wait_procs([proc])
        os._exit(0)

    run_thread.join()

if __name__ == "__main__":
   start()
