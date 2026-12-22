# Choosing a retry budget for a label printer

A print request has a job identifier and a maximum number of attempts. Count the first submission as attempt one. With a budget of three, only two retries remain after the first failure.

Distinguish a rejected job from a lost acknowledgement. Retrying a rejected job after fixing the paper tray may be safe. If the printer accepted a job but the response was lost, check the queue for the same identifier before sending another copy.

Record the attempt number and outcome. Keep the address on the parcel label out of diagnostic logs. Test the ambiguous case with a fake printer that accepts a job and then raises a timeout.
