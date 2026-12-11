FROM nginx:alpine
RUN apk add --no-cache openssh-client python3
COPY tunnel.py /opt/tunnel.py
ENTRYPOINT ["python3", "-u", "/opt/tunnel.py"]
