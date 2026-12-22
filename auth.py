import os
import jwt
from datetime import datetime,timedelta
from passlib.context import CryptContext
from fastapi import Depends,HTTPException,status
from fastapi.security import OAuth2PasswordBearer,OAuth2PasswordRequestForm

pwd_context = CryptContext(schemes = ["pbkdf2_sha256"],deprecated = "auto") #密码哈希工具
SECRET_KEY = os.getenv("SECRET_KEY","9527") #密钥，用于签发和验证Token
ALGORITHM = "HS256" #签名算法
ACCESS_TOKEN_EXPIRE_MINUTES = 30 #Token 过期时间
fake_users_db = {
    "123":{
        "user_id":"1",
        "phone":"123",
        "hashed_password":pwd_context.hash("123456"),
        "nickname":"默认用户"
    }
}
oauth2_scheme = OAuth2PasswordBearer(tokenUrl = "token")
#密码校验
def verify_password(plain_password,hashed_password):
    return pwd_context.verify(plain_password,hashed_password)
#获取密码哈希
def get_password_hash(password):
    return pwd_context.hash(password)
#获取用户
def get_user(db,subject:str):
    if subject in db:
        return db[subject]
    return None
#认证用户
def authenticate_user(fake_db,subject:str,password:str):
    user = get_user(fake_db,subject)
    if not user:
        return False
    if not verify_password(password,user["hashed_password"]):
        return False
    return user
#创建访问令牌
def create_access_token(data:dict,expires_delta:timedelta | None = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now() + expires_delta #当前UTC时间+过期时间
    else:
        expire = datetime.now() + timedelta(minutes = 15)
    to_encode.update({"exp":expire}) #更新Token数据，新增JWT标准的过期时间，jwt.decode会自动校验它
    encoded_jwt = jwt.encode(to_encode,SECRET_KEY,algorithm = ALGORITHM) #生成带签名的完整JWT字符串（数据+密匙+算法）
    return encoded_jwt #返回完整的JWT字符串
#获取当前用户
def get_current_user(token:str = Depends(oauth2_scheme)):
    credentials_exception = HTTPException(
        status_code = status.HTTP_401_UNAUTHORIZED,
        detail = "无法验证凭证",
        headers = {"www-Authenticate":"Bearer"}
    )#预先定义好统一的认证失败异常
    try:
        payload = jwt.decode(token,SECRET_KEY,algorithms = [ALGORITHM])
        subject = payload.get("sub")
        if subject is None:
            raise credentials_exception
        user_id:str = payload.get("user_id")
        if user_id is None:
            raise credentials_exception
        token_data = {"subject":subject,"user_id":user_id}
    except jwt.PyJWTError:
        raise credentials_exception
    user = get_user(fake_users_db,subject = token_data["subject"])
    if user is None:
        raise credentials_exception
    return user