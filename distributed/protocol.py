"""Names shared by the master and the workers so they can find each other over Pyro5."""

import serpent # serializer

QUEUE_OBJECT_ID = "ocr.queue"

STATUS_TASK = "task"  # an image to process
STATUS_WAIT = "wait"  # noa available task right now
STATUS_STOP = "stop"  # all images are done

def make_queue_uri(host: str, port: int) -> str:
    # Pyro5 URI format: PYRO:<object id>@<host>:<port>
    return f"PYRO:{QUEUE_OBJECT_ID}@{host}:{port}"


# Turns base64 data back into bytes.
def to_bytes(data) -> bytes:
    return serpent.tobytes(data)
