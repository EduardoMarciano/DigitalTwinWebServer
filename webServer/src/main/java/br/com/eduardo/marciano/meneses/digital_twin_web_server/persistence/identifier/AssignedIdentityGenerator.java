package br.com.eduardo.marciano.meneses.digital_twin_web_server.persistence.identifier;

import org.hibernate.engine.spi.SharedSessionContractImplementor;
import org.hibernate.id.IdentityGenerator;

public class AssignedIdentityGenerator extends IdentityGenerator {

	@Override
	public boolean generatedOnExecution(Object entity, SharedSessionContractImplementor session) {
		return session.getEntityPersister(null, entity).getIdentifier(entity, session) == null;
	}

	@Override
	public boolean allowAssignedIdentifiers() {
		return true;
	}
}
