package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.applicationinformation;

import jakarta.persistence.Cacheable;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.Id;
import jakarta.persistence.Table;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.Setter;
import org.hibernate.annotations.Cache;
import org.hibernate.annotations.CacheConcurrencyStrategy;

@Entity
@Table(name = "application_information")
@Cacheable
@Getter @Setter
@NoArgsConstructor
@Cache(usage = CacheConcurrencyStrategy.READ_WRITE, region = "application-information")
public class ApplicationInformation {

	@Id
	private Long id;

	@Column(name = "application_name", nullable = false, unique = true)
	private String applicationName;
}
