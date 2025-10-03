from dotenv import load_dotenv
import os
from typing import List, Optional, Dict
import requests
from pydantic import BaseModel
import mlflow
import dspy

load_dotenv()
anthropic_api_key = os.getenv('anthropic_api_key')
zoom_secret = os.getenv('zoom_secret')
zoom_auth_url = os.getenv('zoom_auth_url')
zoom_users_url = os.getenv('zoom_users_url')
zoom_cc_users_url = os.getenv('zoom_cc_users_url')

# MLflow configuration
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("DSPy_ZCC_Audit")
mlflow.dspy.autolog()

# LM Configuration
lm = dspy.LM('claude-sonnet-4-5-20250929', 
             api_key=anthropic_api_key,
             temperature=0.0)
dspy.configure(lm=lm)

def getZoomBearer(zoom_secret):
    url = zoom_auth_url
    headers = { 
        "Authorization": f"Basic {zoom_secret}",
        "Content-Type": "application/x-www-form-urlencoded"
        }
    response = requests.post(url, headers=headers)
    response.raise_for_status()
    zoom_bearer = response.json().get("access_token")
    return zoom_bearer

zoom_bearer = getZoomBearer(zoom_secret)

#==============================#
#  ----  Data Models   ----    #
#==============================#

class ZoomMeetingsUser(BaseModel):
    id: str
    first_name: str
    last_name: str
    status: str
    email: str

class ZoomCCUser(BaseModel):
    user_id: str
    display_name: str
    user_email: str

#==============================#
#  ----  Gather Tools  ----    #
#==============================#
zoomMeetingsUsers: List[ZoomMeetingsUser] = []
zoomCCUsers: List[ZoomCCUser] = []

def get_zoom_meetings_users():
    """Use Zoom API to get list of Zoom Meetings users."""

    next_page_token: Optional[str] = ''

    while True:
        url = zoom_users_url
        headers = { "Authorization": f"Bearer {zoom_bearer}" }
        params = {"page_size": 300}
        if next_page_token:
            params["next_page_token"] = next_page_token
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()
        users_data = response.json().get("users", [])
        next_page_token = response.json().get("next_page_token", '')
        zoomMeetingsUsers.extend([ZoomMeetingsUser(**user) for user in users_data])
        

        if not next_page_token:
            break

    return zoomMeetingsUsers

def get_zoom_cc_users():
    """Use Zoom API to get list of Zoom Contact Center users."""

    next_page_token: Optional[str] = ''
    
    while True:
        url = zoom_cc_users_url
        headers = { "Authorization": f"Bearer {zoom_bearer}" }
        params = {"page_size": 300}
        if next_page_token:
            params["next_page_token"] = next_page_token
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()
        users_data = response.json().get("users", [])
        next_page_token = response.json().get("next_page_token", '')
        zoomCCUsers.extend([ZoomCCUser(**user) for user in users_data])

        if not next_page_token:
            break

    return zoomCCUsers

#==============================#
#  ---  DSPy Signatures  ---   #
#==============================#

class auditUsers(dspy.Signature):
    """Audit Zoom Meetings and Zoom Contact Center users to find Contact Center
    users that need to be removed based on their Zoom Meetings user account status.
    Inactive Zoom Meetings users should not have Contact Center accounts.
    """

    zoomUsers: List[ZoomMeetingsUser] = dspy.InputField(description="List of Zoom Meetings users")
    zoomCCUsers: List[ZoomCCUser] = dspy.InputField(description="List of Zoom Contact Center users")
    usersToRemove: Optional[str] = dspy.OutputField(description="List of Contact Center users to remove in JSON format")

class doubleCheck(dspy.Signature):
    """Double check the list of Contact Center users to remove. Users to remove should appear in BOTH the zoomUsers and zoomCCUsers lists."""

    zoomUsers: List[ZoomMeetingsUser] = dspy.InputField(description="List of Zoom Meetings users")
    zoomCCUsers: List[ZoomCCUser] = dspy.InputField(description="List of Zoom Contact Center users")
    usersToRemove: Optional[str] = dspy.InputField()
    verifiedUsersToRemove: Optional[str] = dspy.OutputField(description="Verified list of Contact Center users to remove. Simple Markdown list format")
    removedFromOriginalList: Optional[str] = dspy.OutputField(description="List of Contact Center users removed from the original removal list. Simple Markdown list format")

#==============================#
#  ---  Audit Module  ---      #
#==============================#

class ZoomCCAudit(dspy.Module):
    def __init__(self):
        super().__init__()

        self.auditUsers = dspy.ReAct(
            auditUsers,
            tools = [
                get_zoom_meetings_users,
                get_zoom_cc_users
            ]
        )
        self.doubleCheck = dspy.ChainOfThought(doubleCheck)

    def forward(self):
        zoomAuditAgent = self.auditUsers()
        doubleCheckAgent = self.doubleCheck(zoomUsers = zoomMeetingsUsers,zoomCCUsers = zoomCCUsers, usersToRemove = zoomAuditAgent.usersToRemove)

#==============================#
#     ----   Main   ----       #
#==============================#
def Main():
    zoomCCAudit = ZoomCCAudit()
    zoomCCAudit()

if __name__ == "__main__":
    Main()
