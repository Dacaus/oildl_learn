apt update
apt install openssh-client git -y
apt install -y python3.12-venv
python -m venv .venv --system-site-packages
source .venv/bin/activate
echo "source /workspaces/oildl/.venv/bin/activate" >> ~/.bashrc
ssh-keyscan github.com >> ~/.ssh/known_hosts