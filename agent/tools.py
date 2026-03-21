import subprocess 
import logging
import os
from langchain_core.runnables import RunnableConfig
from watchdog.observers import Observer
from panel import state
from watchdog.events import FileSystemEventHandler
from langchain.tools import tool, InjectedToolCallId
from langchain_core.messages import ToolMessage, SystemMessage, HumanMessage, AIMessage, add_messages
from typing import Tuple, Optional, List, Sequence, TypedDict, Annotated
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition 


# Module level vaiables
logger = logging.getLogger(__name__) #logger object called __main__ or the name of the file

#Classes 
class Agent_State(TypedDict):
    messages: Annotated[List, add_messages]
    current_counter: int

class RFDiffusionWatcher(FileSystemEventHandler):

    def __init__(self, output_dir:str, temp_prefix:str, design_name:str, start_counter:int, expected_designs:int, app, config):
        self.output_dir = output_dir
        self.temp_prefix = temp_prefix
        self.design_name = design_name
        self.start_counter = start_counter
        self.expected_designs = expected_designs
        self.app = app 
        self.config = config
        #self.new_files = [] #state accumulator, keeps track on new designs, at the end with len() 
        #number of designs can be count and loops with RFDiffusionWatcher can be finished
    def on_closed(self, event): #calling the method of FileSystemEventHandler; doesnt rename the file 
        #but searching for file and pass the path to selfprocess_and_rename() 
        if not event.is_directory and event.src_path.endswith("pdb.") and self.temp_prefix in event.src_path:
            logger.info("Docker finished writing and closed: %s", event.src_path)
            self.rename(event.src_path)
    def rename(self, original_path: str): 
        new_name = f"{self.design_name}_{self.start_counter}"
        final_path = os.path.join(self.output_dir, new_name)
        try: 
            os.rename(original_path, final_path)
            #self.new_files.append(final_path), dont need now
            logger.info("File renamed to %s", new_name)
            message = f"Backbone design for {new_name} is complete and saved as {final_path}. Start the MPNN design step for this backbone."
            self.send_msg_to_agent(message)
            self.start_counter += 1
            """if len(self.new_files) == self.expected_designs: #thing about is the step is needed, 
                #because we anyway will evaluate each AlphaFold design separatly to start partial diffusion
                #evetially right after AlphaFold and Filtering is done 
                logger.info("All %s designs complete! RFDiffusion denovo design is finished.", self.expected_designs)"""
                
        except Exception as e:
            logger.error("Failed to rename file %s: %s", original_path, str(e))

    def send_msg_to_agent(self, message:str):
        payload = {"messages": [ToolMessage(content=message, tool_call_id = self.tool_call_id)]} 
        self.app.update_state(self.config, payload)
        logger.info("Successfully sent message into Agent's memory!")

# Helper functions

# agent tools
def get_container_cmd(
    *, #Keyword-Only Argument separator
    runner_type: str,
    image: str,
    mounts: Sequence[Tuple[str, str]],
    inner_cmd: Sequence[str],
    container_name: str,
    target_gpu_uuid: Optional[str] = None,
) -> List[str]:
   
    if runner_type == "docker":
        cmd: List[str] = ["docker", "run", "--rm", "--name", container_name]
        if target_gpu_uuid and "device=" in target_gpu_uuid:
            cmd.extend(["--gpus", target_gpu_uuid])
        else:
            cmd.extend(["--gpus", "all"])

        for src, dst in mounts:
            cmd.extend(["-v", f"{src}:{dst}"])

    elif runner_type == "apptainer":
        cmd = ["apptainer", "exec", "--nv"]
        for src, dst in mounts:
            cmd.extend(["-B", f"{src}:{dst}"])
    else:
        raise ValueError(f"Unsupported runner type: {runner_type}")

    cmd.append(image)
    cmd.extend(inner_cmd)
    return cmd

def run_container_asynchron(*,
    logger: logging.Logger,
    runner_type: str,
    cmd: Sequence[str], #python type hints are ignored at runtime, its a hint for developers
    container_name: str,
) -> None:
    
    """
    Launches a container in the background. 
    Returns True if the launch was successful, False if it failed to start.
    """
    
    logger.info("Starting conatiner asynchron: %s, runner type: %s", container_name, runner_type)
    logger.debug("Container command: %s", " ".join(map(str, cmd))) # .join(map(str, cmd)) converts each element of cmd list to str
    log_file_path = f"./{container_name}_log.txt"

    
    with open(log_file_path, "w") as log_file:
        subprocess.Popen(
            cmd, 
            stdout=log_file, 
            stderr=subprocess.STDOUT #in comparison to PIPE STDOUT saves stderr also to the log_file
        )
    logger.info("Container %s is running asynchronously. Logs are being written to %s.", container_name, log_file_path)
    
@tool
def trigger_rfdiffusion_denovo(
    *,
    logger: logging.Logger,
    runner_type: str,
    target_gpu_uuid: Optional[str],
    rf_image: str,
    input_dir: str,
    rf_output_dir: str,
    lab_rf_models: str,
    rf_input_name: str,
    rf_design_name: str,
    rf_contigs: str,
    ppi_hot_spots: str,
    current_counter: int,
    num_designs: int,
    tool_id: Annotated[str, InjectedToolCallId],
    config: RunnableConfig, #type hint for config object, is passed by langgraph when the tool is called

) -> Tuple[str, int]:
    
    """
    Submits an RF Diffusion job to the background cluster. 
    Does NOT wait for the job to finish.
    """
    logger.info("Generating %s de novo designs", num_designs)
    os.makedirs(rf_output_dir, exist_ok=True)

    temp_prefix = f"temp_denovo_{current_counter}"
    container_name = f"RF_Denovo_{current_counter}"

    mounts = [(input_dir, "/input"), (rf_output_dir, "/output"), (lab_rf_models, "/models")]
    inner_cmd = [
        "python", "scripts/run_inference.py",
        f"inference.output_prefix=/output/{temp_prefix}",
        "inference.model_directory_path=/models",
        f"inference.input_pdb=/input/{rf_input_name}",
        f"inference.num_designs={num_designs}",
        f"contigmap.contigs={rf_contigs}",
        f"ppi.hotspot_res={ppi_hot_spots}",
        "denoiser.noise_scale_ca=0",
        "denoiser.noise_scale_frame=0",
    ]

    cmd = get_container_cmd(
        runner_type=runner_type,
        image=rf_image,
        mounts=mounts,
        inner_cmd=inner_cmd,
        container_name=container_name,
        target_gpu_uuid=target_gpu_uuid,
    )

    try:
        run_container_asynchron(logger=logger, runner_type=runner_type, cmd=cmd, container_name=container_name)
        watcher = RFDiffusionWatcher(tool_call_id=tool_id, output_dir=rf_output_dir, temp_prefix=temp_prefix, design_name=rf_design_name, start_counter=current_counter, expected_designs=num_designs, app=app, config=config)
        observer = Observer()
        observer.schedule(watcher, path=rf_output_dir, recursive=False)
        observer.start() 
        logger.info("RF Diffusion watcher started.")
        return f"Success: RF Diffusion is now running in the background.Current_counter is {current_counter}", current_counter
    except Exception as e:
        logger.error("Failed to trigger RF Diffusion with error: %s", str(e))
        return f"Failed to trigger RF Diffusion with error: {str(e)}", current_counter
    

tools_list = [trigger_rfdiffusion_denovo] #add later tools
llm = None #initialize your LLM here, e.g. ChatOpenAI(model="gpt-4-0613")
llm_with_tools = llm.bind_tools(tools_list)  
def call_llm(state: Agent_State):
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}



# calling the tool
out_RFDiffusion_denovo = trigger_rfdiffusion_denovo.invoke(tool_call_args) 

# raw_result is now literally: ("Success...", 5)
agent_message, safe_counter = out_RFDiffusion_denovo

# Update LangGraph state directly
state["current_counter"] = safe_counter
# Give the str as output of function back to the LLM so it knows what happened
state["messages"].append(ToolMessage(content=agent_message, tool_call_id=tool_call_args["tool_call_id"]))



config = {
    "thread_id": "Jonas",

}

def construct_graph():
    graph = StateGraph(Agent_State)
    tool_node = ToolNode(tools_list) 
    graph.add_node("tools", tool_node)
    graph.add_node("agent", call_llm) # write call_llm function 
    graph.add_edge("agent", "tools")
    graph.add_edge(START, "agent") # Entery Point of the Agent, agent.set_entry_point("agent") can also be used
    return graph.compile()


app = construct_graph() 
