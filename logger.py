import logging
from typing import List,Any
import json
from datetime import datetime
import os

logging.basicConfig(level=logging.INFO)
logger=logging.getLogger(__name__)

def log_output(operation:str,query:str,retrieved_chunks:List[str],similarity_scores:List[float],sources:List[str],answer:str,evaluation:str)->None:
    try:
        log_entry={"timestamp":datetime.now().isoformat(),"operation":operation,"query":query,"retrieved_chunks":retrieved_chunks,"similarity_scores":similarity_scores,"sources":sources,"answer":answer,"evaluation":evaluation}
        log_dir="logs"
        if not os.path.exists(log_dir):
            os.makedir(log_dir)
        log_file=os.path.join(log_dir,f"qa_loga_{datetime.now().strftime('%Y%m%d')}.jsonl")
        with open(log_file,"a") as f:
            f.write(json.dumps(log_entry)+"\n")
    except Exception as e:
        logger.error(f"Error in logging :{str(e)}")